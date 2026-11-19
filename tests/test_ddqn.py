import numpy as np
import pytest
import torch
import torch.nn as nn

from agents.ddqn import DDQNAgent

@pytest.fixture
def ddqn_config():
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


class FixedQNetwork(nn.Module):
    """Return predetermined Q-values for testing."""

    def __init__(self, q_values):
        super().__init__()
        self.register_buffer(
            "q_values",
            torch.tensor(q_values, dtype=torch.float32),
        )

    def forward(self, states):
        return self.q_values.unsqueeze(0).expand(states.shape[0], -1)


def test_ddqn_td_target(ddqn_config):
    """Online network selects actions; target network evaluates them."""
    agent = DDQNAgent(obs_dim=8, act_dim=3, config=ddqn_config)

    agent.q_network = FixedQNetwork([1.0, 5.0, 2.0])
    agent.target_network = FixedQNetwork([10.0, 3.0, 4.0])

    next_states = torch.zeros((1, 8))
    rewards = torch.tensor([-0.1])
    dones = torch.tensor([0.0])

    targets = agent.compute_td_targets(
        next_states, rewards, dones
    )

    # Online selects action 1, target evaluates it as 3.0.
    expected = -0.1 + 0.99 * 3.0

    assert torch.allclose(
        targets,
        torch.tensor([expected]),
        atol=1e-6,
    )

def test_ddqn_update(ddqn_config):
    """Verify that DDQN can perform a training update."""
    agent = DDQNAgent(obs_dim=8, act_dim=3, config=ddqn_config)

    for i in range(20):
        state = np.random.rand(8)
        next_state = np.random.rand(8)

        agent.memorize(
            state,
            i % 3,
            -0.1,
            next_state,
            False,
        )

    loss = agent.update()

    assert loss is not None
    assert np.isfinite(float(loss))