
"""Deep Q-Network (DQN) components for discrete battery control."""

import random
from collections import deque

import numpy as np
import torch
import torch.nn as nn

from copy import deepcopy

import torch.nn.functional as F
from torch.optim import Adam


class QNetwork(nn.Module):
    """Estimate Q-values for all discrete actions given an observation."""

    def __init__(self, obs_dim: int, act_dim: int, hidden_sizes=(128, 128)):
        super().__init__()

        layers = []
        input_dim = obs_dim

        for hidden_dim in hidden_sizes:
            layers.append(nn.Linear(input_dim, hidden_dim))
            layers.append(nn.ReLU())
            input_dim = hidden_dim

        layers.append(nn.Linear(input_dim, act_dim))

        self.network = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.network(obs)


class ReplayBuffer:
    """Store transitions and sample random minibatches for DQN training."""

    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Replay buffer capacity must be positive")

        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, terminated):
        """Store a transition from the environment."""
        self.buffer.append((
            np.array(state, dtype=np.float32, copy=True),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32, copy=True),
            bool(terminated),
        ))

    def sample(self, batch_size: int):
        """Sample transitions uniformly without replacement."""
        if batch_size <= 0 or batch_size > len(self.buffer):
            raise ValueError("Invalid replay batch size")

        batch = random.sample(self.buffer, batch_size)

        states, actions, rewards, next_states, terminated = zip(*batch)

        return (
            torch.as_tensor(np.stack(states), dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.long),
            torch.as_tensor(rewards, dtype=torch.float32),
            torch.as_tensor(np.stack(next_states), dtype=torch.float32),
            torch.as_tensor(terminated, dtype=torch.float32),
        )

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    """DQN agent with epsilon-greedy exploration and experience replay."""

    def __init__(self, obs_dim: int, act_dim: int, config: dict):
        self.config = config
        self.act_dim = act_dim

        self.gamma = config["gamma"]
        self.batch_size = config["batch_size"]
        self.learning_starts = config["learning_starts"]
        self.train_frequency = config["train_frequency"]
        self.target_update_frequency = config["target_update_frequency"]
        self.max_grad_norm = config["max_grad_norm"]

        # Online Q-network
        self.q_network = QNetwork(
            obs_dim,
            act_dim,
            hidden_sizes=config["hidden_sizes"],
        )

        # Target Q-network
        self.target_network = deepcopy(self.q_network)
        self.target_network.eval()

        for param in self.target_network.parameters():
            param.requires_grad_(False)

        # Optimizer
        self.optimizer = Adam(
            self.q_network.parameters(),
            lr=config["learning_rate"],
        )

        # Experience replay
        self.replay_buffer = ReplayBuffer(
            capacity=config["replay_buffer_size"],
        )

        self.training_steps = 0

    def select_action(self, obs, epsilon: float = 0.0) -> int:
        """Select an action using an epsilon-greedy policy."""
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")

        if random.random() < epsilon:
            return random.randrange(self.act_dim)

        state = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)

        with torch.no_grad():
            q_values = self.q_network(state)

        return int(q_values.argmax(dim=1).item())

    def store_transition(
        self,
        state,
        action,
        reward,
        next_state,
        terminated,
    ):
        """Store one transition in replay memory."""
        self.replay_buffer.add(
            state,
            action,
            reward,
            next_state,
            terminated,
        )

    def compute_td_targets(self, next_states, rewards, terminated):
        """Compute standard DQN Bellman targets."""
        with torch.no_grad():
            next_q_values = self.target_network(next_states)
            max_next_q = next_q_values.max(dim=1).values

            targets = (
                rewards
                + self.gamma * (1.0 - terminated) * max_next_q
            )

        return targets

    def update(self):
        """Perform one gradient update using a replay minibatch."""
        if len(self.replay_buffer) < max(
            self.batch_size,
            self.learning_starts,
        ):
            return None

        (
            states,
            actions,
            rewards,
            next_states,
            terminated,
        ) = self.replay_buffer.sample(self.batch_size)

        # Q(s, a) for the actions actually taken
        q_values = self.q_network(states)
        current_q = q_values.gather(
            dim=1,
            index=actions.unsqueeze(1),
        ).squeeze(1)

        # Bellman targets
        targets = self.compute_td_targets(
            next_states,
            rewards,
            terminated,
        )

        # Huber loss
        loss = F.smooth_l1_loss(current_q, targets)

        self.optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.q_network.parameters(),
            self.max_grad_norm,
        )

        self.optimizer.step()

        return float(loss.item())

    def update_target(self):
        """Synchronize the target network with the online network."""
        self.target_network.load_state_dict(
            self.q_network.state_dict()
        )

    def get_epsilon(self, step: int) -> float:
        """Linearly decay epsilon over environment steps."""
        start = self.config["epsilon_start"]
        end = self.config["epsilon_end"]
        decay_steps = self.config["epsilon_decay_steps"]

        fraction = min(1.0, step / max(1, decay_steps))

        return start + fraction * (end - start)

    def train_step(self, step: int):
        """Update networks according to the training schedule."""
        self.training_steps = step

        loss = None

        if (
            step >= self.learning_starts
            and step % self.train_frequency == 0
        ):
            loss = self.update()

        if step % self.target_update_frequency == 0:
            self.update_target()

        return loss

    def policy(self, obs, env=None) -> int:
        """Greedy policy for evaluation without exploration."""
        return self.select_action(obs, epsilon=0.0)
