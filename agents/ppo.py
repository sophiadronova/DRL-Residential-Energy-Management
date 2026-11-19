"""PPO
  ActorCritic    the actor outputs the mean battery power in [-1, 1] units, a learned
                 log-std makes it a Gaussian, the critic estimates the value of an observation.
  RolloutBuffer  holds n_steps of experience, then turns it into advantages with GAE.
  PPOAgent       collects rollouts from the environment and improves the networks with the clipped
                 PPO loss. agent.policy(obs, env) is the deterministic policy the harness evaluates.

The training loop that decides when to stop, validate and save the best checkpoint lives in
harness/run_ppo.py.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

DEFAULT_CONFIG = {
    "hidden_sizes": (64, 64),
    "learning_rate": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip_range": 0.2,
    "n_steps": 2048,  # environment steps collected per update
    "n_epochs": 10,  # passes over each rollout
    "batch_size": 64,
    "ent_coef": 0.0,
    "vf_coef": 0.5,
    "max_grad_norm": 0.5,
    "log_std_init": -0.5,
    "reward_scaling": 100.0,  # agent-side: hourly costs are ~0.01 GBP, so scale rewards to ~1
    "anneal_lr": True,
    "target_kl": None,  # stop a rollout's epochs early if the policy moved this far (None = never)
}


def _mlp(in_dim: int, hidden_sizes, out_dim: int, out_gain: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    last = in_dim
    for size in hidden_sizes:
        linear = nn.Linear(last, size)
        nn.init.orthogonal_(linear.weight, np.sqrt(2))
        nn.init.zeros_(linear.bias)
        layers += [linear, nn.Tanh()]
        last = size
    out = nn.Linear(last, out_dim)
    nn.init.orthogonal_(out.weight, out_gain)
    nn.init.zeros_(out.bias)
    layers.append(out)
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    """Gaussian policy with a state-independent log-std, plus a separate value network."""

    def __init__(self, obs_dim: int, act_dim: int = 1, hidden_sizes=(64, 64), log_std_init: float = -0.5):
        super().__init__()
        self.actor = _mlp(obs_dim, hidden_sizes, act_dim, out_gain=0.01)  # small start: near-zero actions
        self.critic = _mlp(obs_dim, hidden_sizes, 1, out_gain=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), float(log_std_init)))

    def distribution(self, obs: torch.Tensor) -> Normal:
        mean = self.actor(obs)
        return Normal(mean, self.log_std.exp().expand_as(mean))

    def value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        dist = self.distribution(obs)
        return dist.log_prob(actions).sum(-1), dist.entropy().sum(-1), self.value(obs)


def compute_gae(rewards, values, dones, last_value: float, gamma: float, lam: float):
    """Generalised advantage estimation.

    dones[t] = 1 means the episode ended after step t, so nothing flows back from step t+1.
    A time-limit end is handled by the caller, who folds gamma * V(next obs) into rewards[t].
    Returns (advantages, returns) as float32 arrays.
    """
    rewards = np.asarray(rewards, dtype=np.float64)
    values = np.asarray(values, dtype=np.float64)
    dones = np.asarray(dones, dtype=np.float64)
    n = len(rewards)
    advantages = np.zeros(n)
    last_gae = 0.0
    for t in reversed(range(n)):
        next_value = last_value if t == n - 1 else values[t + 1]
        nonterminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * nonterminal - values[t]
        last_gae = delta + gamma * lam * nonterminal * last_gae
        advantages[t] = last_gae
    return advantages.astype(np.float32), (advantages + values).astype(np.float32)


class RolloutBuffer:
    """Fixed-size store for one rollout of experience."""

    def __init__(self, n_steps: int, obs_dim: int, act_dim: int):
        self.n_steps = n_steps
        self.obs = np.zeros((n_steps, obs_dim), dtype=np.float32)
        self.actions = np.zeros((n_steps, act_dim), dtype=np.float32)
        self.log_probs = np.zeros(n_steps, dtype=np.float32)
        self.rewards = np.zeros(n_steps, dtype=np.float32)
        self.values = np.zeros(n_steps, dtype=np.float32)
        self.dones = np.zeros(n_steps, dtype=np.float32)
        self.advantages = np.zeros(n_steps, dtype=np.float32)
        self.returns = np.zeros(n_steps, dtype=np.float32)
        self.pos = 0

    def add(self, obs, action, log_prob, reward, value, done) -> None:
        i = self.pos
        self.obs[i], self.actions[i], self.log_probs[i] = obs, action, log_prob
        self.rewards[i], self.values[i], self.dones[i] = reward, value, float(done)
        self.pos += 1

    @property
    def full(self) -> bool:
        return self.pos >= self.n_steps

    def finish(self, last_value: float, gamma: float, lam: float) -> None:
        self.advantages, self.returns = compute_gae(self.rewards, self.values, self.dones,
                                                    last_value, gamma, lam)

    def reset(self) -> None:
        self.pos = 0


class PPOAgent:
    def __init__(self, obs_dim: int, act_dim: int = 1, config: dict | None = None):
        self.cfg = {**DEFAULT_CONFIG, **(config or {})}
        self.obs_dim, self.act_dim = obs_dim, act_dim
        self.net = ActorCritic(obs_dim, act_dim, tuple(self.cfg["hidden_sizes"]), self.cfg["log_std_init"])
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.cfg["learning_rate"], eps=1e-5)
        self.buffer = RolloutBuffer(self.cfg["n_steps"], obs_dim, act_dim)

    # acting 
    @torch.no_grad()
    def act(self, obs):
        """Sample an action. Returns (action, log_prob, value). Clip it before sending it to the environment."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
        dist = self.net.distribution(obs_t)
        action = dist.sample()
        return (action.squeeze(0).numpy(), float(dist.log_prob(action).sum()),
                float(self.net.value(obs_t)))

    @torch.no_grad()
    def value(self, obs) -> float:
        return float(self.net.value(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)))

    @torch.no_grad()
    def policy(self, obs, env=None) -> np.ndarray:
        """Deterministic policy for evaluation. The mean action, clipped to the action range."""
        mean = self.net.actor(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0))
        return np.clip(mean.squeeze(0).numpy(), -1.0, 1.0).astype(np.float32)

    # collecting
    def collect_rollout(self, env, obs):
        """Fill the buffer with n_steps of experience, resetting the env when an episode ends.

        Returns (obs, episode_costs) - the observation to continue from and the cost (GBP) of every
        episode that finished during this rollout. The env's time limit is a truncation, not the real
        end of the task. Gamma * V(next obs) is added to that step's reward instead of cutting
        the return off.
        """
        self.buffer.reset()
        scale, gamma = self.cfg["reward_scaling"], self.cfg["gamma"]
        episode_costs: list[float] = []
        while not self.buffer.full:
            action, log_prob, value = self.act(obs)
            next_obs, reward, terminated, truncated, info = env.step(np.clip(action, -1.0, 1.0))
            reward = float(reward) * scale
            if truncated and not terminated:
                reward += gamma * self.value(next_obs)
            done = terminated or truncated
            self.buffer.add(obs, action, log_prob, reward, value, done)
            if done:
                if "episode" in info:
                    episode_costs.append(float(info["episode"]["cost"]))
                obs, _ = env.reset()
            else:
                obs = next_obs
        self.buffer.finish(self.value(obs), gamma, self.cfg["gae_lambda"])
        return obs, episode_costs

    # learning
    def set_progress(self, fraction_done: float) -> None:
        """Linearly anneal the learning rate to zero as training progresses."""
        if self.cfg["anneal_lr"]:
            lr = self.cfg["learning_rate"] * max(1.0 - fraction_done, 0.0)
            for group in self.optimizer.param_groups:
                group["lr"] = lr

    def update(self) -> dict:
        """Run n_epochs of minibatch updates on the current rollout with the clipped PPO loss."""
        buf, cfg = self.buffer, self.cfg
        obs = torch.as_tensor(buf.obs)
        actions = torch.as_tensor(buf.actions)
        old_log_probs = torch.as_tensor(buf.log_probs)
        advantages = torch.as_tensor(buf.advantages)
        returns = torch.as_tensor(buf.returns)

        n = buf.n_steps
        stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clip_fraction": []}
        stop = False
        for _ in range(cfg["n_epochs"]):
            order = torch.randperm(n)
            for start in range(0, n, cfg["batch_size"]):
                idx = order[start:start + cfg["batch_size"]]
                adv = advantages[idx]
                adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)

                new_log_probs, entropy, values = self.net.evaluate_actions(obs[idx], actions[idx])
                log_ratio = new_log_probs - old_log_probs[idx]
                ratio = log_ratio.exp()
                clipped = torch.clamp(ratio, 1.0 - cfg["clip_range"], 1.0 + cfg["clip_range"])
                policy_loss = -torch.min(ratio * adv, clipped * adv).mean()
                value_loss = 0.5 * (returns[idx] - values).pow(2).mean()
                loss = policy_loss + cfg["vf_coef"] * value_loss - cfg["ent_coef"] * entropy.mean()

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), cfg["max_grad_norm"])
                self.optimizer.step()

                with torch.no_grad():
                    approx_kl = float(((ratio - 1.0) - log_ratio).mean())
                    stats["policy_loss"].append(float(policy_loss))
                    stats["value_loss"].append(float(value_loss))
                    stats["entropy"].append(float(entropy.mean()))
                    stats["approx_kl"].append(approx_kl)
                    stats["clip_fraction"].append(float(((ratio - 1.0).abs() > cfg["clip_range"]).float().mean()))
                if cfg["target_kl"] is not None and approx_kl > 1.5 * cfg["target_kl"]:
                    stop = True
                    break
            if stop:
                break
        return {k: float(np.mean(v)) for k, v in stats.items()}

    # checkpoints
    def state_dict(self) -> dict:
        return {k: v.detach().clone() for k, v in self.net.state_dict().items()}

    def load_state_dict(self, state: dict) -> None:
        self.net.load_state_dict(state)
