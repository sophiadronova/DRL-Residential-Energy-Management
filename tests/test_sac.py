
from collections import deque

import numpy as np
import pytest
import torch

from agents.sac import SACAgent


@pytest.fixture
def sac_config():
    return {
        "hidden_sizes": [64, 64],
        "learning_rate": 0.0003,
        "gamma": 0.99,
        "tau": 0.005,
        "batch_size": 8,
        "buffer_size": 100,
        "learning_starts": 8,
        "alpha": 0.2,
        "auto_entropy_tuning": True,
        "reward_scaling": 100.0,
        "device": "cpu",
    }


@pytest.fixture
def agent(sac_config):
    torch.manual_seed(0)
    np.random.seed(0)

    return SACAgent(
        obs_dim=10,
        act_dim=1,
        config=sac_config,
    )


def get_replay_buffer(agent):
    """Find the ReplayBuffer instance owned by the SAC agent."""
    for value in vars(agent).values():
        if type(value).__name__ == "ReplayBuffer":
            return value

    raise AssertionError("SACAgent has no ReplayBuffer instance.")


def get_transitions(buffer):
    """Find the deque or list containing stored transitions."""
    if isinstance(buffer, (deque, list)):
        return buffer

    for value in vars(buffer).values():
        if isinstance(value, (deque, list)):
            return value

    raise AssertionError("ReplayBuffer storage was not found.")


def add_transitions(agent, n=32):
    """Populate replay memory with random transitions."""
    for _ in range(n):
        state = np.random.randn(10).astype(np.float32)
        action = np.random.uniform(
            -1, 1, size=1
        ).astype(np.float32)
        reward = -np.random.rand()
        next_state = np.random.randn(10).astype(np.float32)
        terminated = False

        agent.memorize(
            state,
            action,
            reward,
            next_state,
            terminated,
        )


def test_action_shape(agent):
    states = torch.randn(32, 10)

    with torch.no_grad():
        actions, log_probs = agent.net.pi(states)

    assert actions.shape == (32, 1)
    assert log_probs.shape == (32,)


def test_action_bounds(agent):
    states = torch.randn(100, 10)

    with torch.no_grad():
        actions, _ = agent.net.pi(states)

    assert torch.all(actions >= -1.0)
    assert torch.all(actions <= 1.0)


def test_log_probs(agent):
    states = torch.randn(32, 10)

    with torch.no_grad():
        _, log_probs = agent.net.pi(states)

    assert log_probs.shape == (32,)
    assert torch.isfinite(log_probs).all()


def test_q_shapes(agent):
    states = torch.randn(32, 10)
    actions = torch.randn(32, 1)

    q1, q2 = agent.net.q(states, actions)

    assert q1.shape == (32,)
    assert q2.shape == (32,)

    assert torch.isfinite(q1).all()
    assert torch.isfinite(q2).all()


def test_deterministic_policy(agent):
    states = torch.randn(32, 10)

    with torch.no_grad():
        actions1, _ = agent.net.pi(
            states,
            deterministic=True,
        )
        actions2, _ = agent.net.pi(
            states,
            deterministic=True,
        )

    assert torch.allclose(actions1, actions2)


def test_stochastic_policy(agent):
    states = torch.randn(32, 10)

    with torch.no_grad():
        actions1, _ = agent.net.pi(states)
        actions2, _ = agent.net.pi(states)

    assert not torch.allclose(actions1, actions2)


def test_replay_buffer(agent):
    add_transitions(agent, n=20)

    buffer = get_replay_buffer(agent)
    transitions = get_transitions(buffer)

    assert len(transitions) == 20


def test_reward_scaling(agent):
    state = np.zeros(10, dtype=np.float32)
    action = np.zeros(1, dtype=np.float32)
    next_state = np.ones(10, dtype=np.float32)

    agent.memorize(
        state,
        action,
        -0.5,
        next_state,
        False,
    )

    buffer = get_replay_buffer(agent)
    transitions = get_transitions(buffer)

    stored_reward = transitions[-1][2]

    assert np.allclose(stored_reward, -50.0)


def test_td_targets_shape(agent):
    batch_size = 8

    next_states = torch.randn(batch_size, 10)
    rewards = torch.randn(batch_size)
    terminated = torch.zeros(batch_size)

    targets = agent.compute_td_targets(
        next_states,
        rewards,
        terminated,
    )

    assert targets.shape == (batch_size,)
    assert torch.isfinite(targets).all()


def test_td_targets_terminal(agent):
    batch_size = 8

    next_states = torch.randn(batch_size, 10)
    rewards = torch.randn(batch_size)
    terminated = torch.ones(batch_size)

    targets = agent.compute_td_targets(
        next_states,
        rewards,
        terminated,
    )

    assert targets.shape == (batch_size,)
    assert torch.allclose(
        targets,
        rewards,
        atol=1e-6,
    )


def test_alpha_positive(agent):
    assert torch.isfinite(agent.alpha).all()
    assert torch.all(agent.alpha > 0)


def test_train_step(agent):
    add_transitions(agent, n=32)

    before = [
        parameter.detach().clone()
        for parameter in agent.net.parameters()
    ]

    agent.train_step(step=100)

    after = list(agent.net.parameters())

    assert any(
        not torch.equal(old, new)
        for old, new in zip(before, after)
    )

    assert all(
        torch.isfinite(parameter).all()
        for parameter in after
    )


def test_checkpoint(agent, sac_config):
    states = torch.randn(32, 10)

    with torch.no_grad():
        actions_before, _ = agent.net.pi(
            states,
            deterministic=True,
        )

    saved_state = agent.state_dict()

    restored_agent = SACAgent(
        obs_dim=10,
        act_dim=1,
        config=sac_config,
    )

    restored_agent.load_state_dict(saved_state)

    with torch.no_grad():
        actions_after, _ = restored_agent.net.pi(
            states,
            deterministic=True,
        )

    assert torch.allclose(
        actions_before,
        actions_after,
        atol=1e-6,
    )


def test_reproducibility(sac_config):
    torch.manual_seed(123)
    np.random.seed(123)

    agent1 = SACAgent(
        obs_dim=10,
        act_dim=1,
        config=sac_config,
    )

    torch.manual_seed(123)
    np.random.seed(123)

    agent2 = SACAgent(
        obs_dim=10,
        act_dim=1,
        config=sac_config,
    )

    states = torch.randn(32, 10)

    with torch.no_grad():
        actions1, _ = agent1.net.pi(
            states,
            deterministic=True,
        )
        actions2, _ = agent2.net.pi(
            states,
            deterministic=True,
        )

    assert torch.allclose(actions1, actions2)
