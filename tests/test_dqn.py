import numpy as np
import pytest
import torch

from agents.dqn import QNetwork, ReplayBuffer, DQNAgent

def test_q_network():
    network = QNetwork(obs_dim=8, act_dim=3)

    states = torch.randn(4, 8)
    q_values = network(states)

    assert q_values.shape == (4, 3)


def test_replay_buffer():
    buffer = ReplayBuffer(capacity=1000)

    for i in range(20):
        state = np.random.rand(8)
        next_state = np.random.rand(8)

        buffer.add(state, i % 3, -0.1, next_state, False)

    batch = buffer.sample(8)

    assert batch[0].shape == (8, 8)
    assert batch[1].shape == (8,)
    assert batch[2].shape == (8,)
    assert batch[3].shape == (8, 8)
    assert batch[4].shape == (8,)
    assert len(buffer) == 20

@pytest.fixture
def dqn_config():
    return {
        "hidden_sizes": [128, 128],
        "learning_rate": 0.0003,
        "gamma": 0.99,
        "batch_size": 8,
        "replay_buffer_size": 100,
        "learning_starts": 8,
        "train_frequency": 4,
        "target_update_frequency": 10,
        "epsilon_start": 1.0,
        "epsilon_end": 0.05,
        "epsilon_decay_steps": 100,
        "max_grad_norm": 10.0,
    }


def test_dqn_action_selection(dqn_config):
    agent = DQNAgent(obs_dim=8, act_dim=3, config=dqn_config)

    obs = np.random.rand(8)

    for _ in range(20):
        action = agent.select_action(obs, epsilon=1.0)
        assert action in (0, 1, 2)

    action = agent.policy(obs)
    assert action in (0, 1, 2)


def test_dqn_epsilon_decay(dqn_config):
    agent = DQNAgent(obs_dim=8, act_dim=3, config=dqn_config)

    assert agent.get_epsilon(0) == pytest.approx(1.0)
    assert agent.get_epsilon(50) == pytest.approx(0.525)
    assert agent.get_epsilon(100) == pytest.approx(0.05)
    assert agent.get_epsilon(200) == pytest.approx(0.05)


def test_dqn_update(dqn_config):
    agent = DQNAgent(obs_dim=8, act_dim=3, config=dqn_config)

    for i in range(20):
        state = np.random.rand(8)
        next_state = np.random.rand(8)

        agent.store_transition(
            state,
            i % 3,
            -0.1,
            next_state,
            False,
        )

    loss = agent.update()

    assert loss is not None
    assert np.isfinite(loss)


def test_dqn_target_update(dqn_config):
    agent = DQNAgent(obs_dim=8, act_dim=3, config=dqn_config)

    with torch.no_grad():
        for param in agent.q_network.parameters():
            param.add_(1.0)

    agent.update_target()

    for online, target in zip(
        agent.q_network.parameters(),
        agent.target_network.parameters(),
    ):
        assert torch.allclose(online, target)
