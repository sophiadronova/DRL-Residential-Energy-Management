"""Soft Actor-Critic (SAC) for continuous action spaces."""

import copy
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

def _mlp(in_dim, hidden_sizes, out_dim, out_gain=1.0):
    """Build a neural network with ReLU hidden layers."""
    layers = []
    last = in_dim

    for size in hidden_sizes:
        linear = nn.Linear(last, size)
        nn.init.orthogonal_(linear.weight, np.sqrt(2))
        nn.init.zeros_(linear.bias)

        layers += [linear, nn.ReLU()]
        last = size

    out = nn.Linear(last, out_dim)
    nn.init.orthogonal_(out.weight, out_gain)
    nn.init.zeros_(out.bias)

    layers.append(out)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian actor and twin Q-networks."""

    def __init__(self, obs_dim, act_dim, hidden_sizes=(256, 256)):
        super().__init__()
        self.actor = _mlp( obs_dim, hidden_sizes, 2 * act_dim, out_gain=0.01)
        self.q1 = _mlp(obs_dim + act_dim, hidden_sizes, 1, out_gain=1.0)
        self.q2 = _mlp(obs_dim + act_dim, hidden_sizes, 1, out_gain=1.0)

    def distribution(self, obs):
        """Return a state-dependent Gaussian action distribution."""
        output = self.actor(obs)
        mean, log_std = output.chunk(2, dim=-1)
        log_std = log_std.clamp(-20, 2)
        return Normal(mean, log_std.exp())

    def pi(self, obs, deterministic=False):
        """Sample bounded actions and compute log probabilities."""
        dist = self.distribution(obs)
        if deterministic:
            return torch.tanh(dist.mean), None

        # reparameterization trick
        raw_actions = dist.rsample()
        actions = torch.tanh(raw_actions)

        # numerically stable tanh log-probability correction
        correction = 2 * (np.log(2.0) - raw_actions - F.softplus(-2 * raw_actions))
        log_probs = (dist.log_prob(raw_actions) - correction).sum(dim=-1)

        return actions, log_probs

    def q(self, obs, actions):
        """Return Q1(s, a) and Q2(s, a)."""
        inputs = torch.cat([obs, actions], dim=-1)

        q1 = self.q1(inputs).squeeze(-1)
        q2 = self.q2(inputs).squeeze(-1)

        return q1, q2


class ReplayBuffer:
    """Replay memory for off-policy SAC training."""

    def __init__(self, capacity):
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        self.buffer.append((
            np.array(state, dtype=np.float32, copy=True),
            np.array(action, dtype=np.float32, copy=True).reshape(-1),
            float(reward),
            np.array(next_state, dtype=np.float32, copy=True),
            float(done),
        ))

    def sample(self, batch_size, device):
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)

        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)

        def tensor(values):
            return torch.as_tensor(np.asarray(values, dtype=np.float32), device=device,)

        return (
            tensor(states),
            tensor(actions),
            tensor(rewards),
            tensor(next_states),
            tensor(dones),
        )

    def __len__(self):
        return len(self.buffer)


class SACAgent:
    """Soft Actor-Critic agent with twin critics and entropy tuning."""

    def __init__(self, obs_dim: int, act_dim: int, config: dict):
        self.config = config
        self.obs_dim = obs_dim
        self.act_dim = act_dim


        self.device = torch.device(self.config.get("device", "cuda" if torch.cuda.is_available() else "cpu",))
        print(f"SAC using device: {self.device}")

        self.gamma = self.config["gamma"]
        self.tau = self.config["tau"]
        self.batch_size = self.config["batch_size"]
        self.learning_starts = self.config["learning_starts"]

        # actor and twin critics
        self.net = ActorCritic(obs_dim, act_dim, tuple(self.config["hidden_sizes"])).to(self.device)

        # target critics
        self.target_q1 = copy.deepcopy(self.net.q1)
        self.target_q2 = copy.deepcopy(self.net.q2)

        for target in (self.target_q1, self.target_q2):
            for param in target.parameters():
                param.requires_grad_(False)

        # separate optimizers for actor and critics
        lr = self.config["learning_rate"]
        self.actor_optimizer = torch.optim.Adam(self.net.actor.parameters(), lr=lr)
        self.q1_optimizer = torch.optim.Adam(self.net.q1.parameters(), lr=lr)
        self.q2_optimizer = torch.optim.Adam( self.net.q2.parameters(), lr=lr)

        # Automatic entropy temperature tuning.
        self.auto_entropy_tuning = self.config["auto_entropy_tuning"]

        if self.auto_entropy_tuning:
            self.log_alpha = torch.tensor(
                np.log(self.config["alpha"]),
                dtype=torch.float32,
                device=self.device,
                requires_grad=True,
            )

            self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=lr)
            self.target_entropy = -float(act_dim)

        else:
            self.fixed_alpha = float(self.config["alpha"])

        self.buffer = ReplayBuffer(self.config["buffer_size"])

    @property
    def alpha(self):
        """Return the current entropy temperature."""
        if self.auto_entropy_tuning:
            return self.log_alpha.exp().detach()

        return torch.tensor(self.fixed_alpha, device=self.device)

    @torch.no_grad()
    def select_action(self, obs, deterministic=False):
        """Select an action from the current policy."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, _ = self.net.pi(obs_t, deterministic=deterministic)

        return action.squeeze(0).cpu().numpy()

    def policy(self, obs, env=None):
        """Deterministic evaluation policy."""
        return self.select_action(obs, deterministic=True)

    def memorize(self, state, action, reward, next_state, done):
        """Store a transition in replay memory."""
        self.buffer.add(
            state,
            action,
            float(reward) * self.config["reward_scaling"],
            next_state,
            done,
        )

    def compute_td_targets(self, next_states, rewards, done):
        """Compute entropy-adjusted Bellman targets."""
        with torch.no_grad():
            next_actions, next_log_probs = self.net.pi(next_states)

            inputs = torch.cat([next_states, next_actions], dim=-1)

            next_q1 = self.target_q1(inputs).squeeze(-1)
            next_q2 = self.target_q2(inputs).squeeze(-1)

            next_q = torch.min(next_q1, next_q2)

            targets = rewards + self.gamma * (1 - done.float()) * (next_q - self.alpha * next_log_probs)

        return targets

    def update_critics(self, states, actions, targets):
        """Update both Q-networks."""
        q1, q2 = self.net.q(states, actions)

        q1_loss = F.mse_loss(q1, targets)
        q2_loss = F.mse_loss(q2, targets)

        self.q1_optimizer.zero_grad()
        q1_loss.backward()
        self.q1_optimizer.step()

        self.q2_optimizer.zero_grad()
        q2_loss.backward()
        self.q2_optimizer.step()

        return q1_loss.item(), q2_loss.item()

    def update_actor(self, states):
        """Update the policy with the soft actor objective."""

        # Keep critic parameters fixed during the actor update.
        for critic in (self.net.q1, self.net.q2):
            critic.requires_grad_(False)

        actions, log_probs = self.net.pi(states)
        q1, q2 = self.net.q(states, actions)

        min_q = torch.min(q1, q2)
        actor_loss = (self.alpha * log_probs - min_q).mean()

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()

        for critic in (self.net.q1, self.net.q2):
            critic.requires_grad_(True)

        return actor_loss.item(), log_probs.detach()

    def update_alpha(self, log_probs):
        """Adjust the entropy temperature automatically."""
        if not self.auto_entropy_tuning:
            return None
        alpha_loss = -(self.log_alpha *(log_probs + self.target_entropy)).mean()
        self.alpha_optimizer.zero_grad()
        alpha_loss.backward()
        self.alpha_optimizer.step()

        return alpha_loss.item()

    @torch.no_grad()
    def soft_update_targets(self):
        """Polyak averaging of target critic parameters."""
        for critic, target in (
            (self.net.q1, self.target_q1),
            (self.net.q2, self.target_q2),
        ):
            for param, target_param in zip(critic.parameters(), target.parameters()):
                target_param.mul_(1 - self.tau)
                target_param.add_(self.tau * param)

    def train_step(self, step):
        """Perform one SAC training update."""
        if (step < self.learning_starts or len(self.buffer) < self.batch_size):
            return None

        states, actions, rewards, next_states, done = (
            self.buffer.sample(self.batch_size, self.device)
        )

        # 1. compute TD targets
        targets = self.compute_td_targets(next_states, rewards, done)

        # 2. update the twin critics
        q1_loss, q2_loss = self.update_critics(states, actions, targets)

        # 3. update the actor
        actor_loss, log_probs = self.update_actor(states)

        # 4. update entropy temperature
        alpha_loss = self.update_alpha(log_probs)

        # 5. soft-update target critics
        self.soft_update_targets()

        return {
            "q1_loss": q1_loss,
            "q2_loss": q2_loss,
            "actor_loss": actor_loss,
            "alpha_loss": alpha_loss,
            "alpha": float(self.alpha.item()),
        }

    def state_dict(self):
        """Return parameters for checkpoint saving."""
        state = {
            "net": copy.deepcopy(self.net.state_dict()),
            "target_q1": copy.deepcopy(self.target_q1.state_dict()),
            "target_q2": copy.deepcopy(self.target_q2.state_dict()),
        }
        if self.auto_entropy_tuning:
            state["log_alpha"] = (self.log_alpha.detach().clone())
        return state

    def load_state_dict(self, state):
        """Restore saved model parameters."""
        self.net.load_state_dict(state["net"])
        self.target_q1.load_state_dict(state["target_q1"])
        self.target_q2.load_state_dict(state["target_q2"])

        if self.auto_entropy_tuning and "log_alpha" in state:
            with torch.no_grad():
                self.log_alpha.copy_(state["log_alpha"])

        self.net.eval()
