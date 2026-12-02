"""Shared checkpoint format for every learning algorithm.

A checkpoint is the best-on-validation model of one training seed. Each algorithm saves it in
the same dict format, and `load_policy` rebuilds the policy(obs, env) callable the harness
evaluates, so the final validation and test runs can reload any algorithm's models the same way.

Format:
    algo          "ppo", "dqn", "ddqn" or "sac"
    seed          training seed
    obs_dim       observation size
    act_dim       number of discrete actions (DQN, DDQN) or action dimensions (PPO, SAC)
    config        the algorithm's settings, enough to rebuild the agent
    best_val_cost validation cost (GBP per year) the model was selected at
    best_step     training step the model was selected at
    state_dict    weights: the whole agent for PPO and SAC, the online Q network for DQN and DDQN
"""

from pathlib import Path

import torch

from agents.ddqn import DDQNAgent
from agents.dqn import DQNAgent
from agents.ppo import PPOAgent
from agents.sac import SACAgent
from energy_env.constants import DDQN, DQN, PPO, SAC

CHECKPOINT_KEYS = ("algo", "seed", "obs_dim", "act_dim", "config", "best_val_cost", "best_step", "state_dict")


def checkpoint_path(run_dir, name: str, seed: int) -> Path:
    """Where one seed's checkpoint lives: <run_dir>/checkpoints/<name>_seed<seed>.pt."""
    return Path(run_dir) / "checkpoints" / f"{name}_seed{seed}.pt"


def save_checkpoint(checkpoint: dict, path) -> Path:
    """Write one seed's best-on-validation model: the weights, the settings needed to rebuild the
    agent, and the validation cost and training step it was picked at."""
    missing = [key for key in CHECKPOINT_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(f"checkpoint is missing {missing}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return path


def load_checkpoint(path) -> dict:
    """Read a checkpoint back as a plain dict."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    missing = [key for key in CHECKPOINT_KEYS if key not in checkpoint]
    if missing:
        raise ValueError(f"{path} is not a checkpoint: missing {missing}")
    return checkpoint


def load_policy(path):
    """Rebuild the deterministic policy(obs, env) the harness evaluates from a saved checkpoint."""
    checkpoint = load_checkpoint(path)
    algo = checkpoint["algo"]
    obs_dim, act_dim, config, state = (checkpoint["obs_dim"], checkpoint["act_dim"],
                                       checkpoint["config"], checkpoint["state_dict"])
    if algo == PPO:
        agent = PPOAgent(obs_dim, act_dim, config)
        agent.load_state_dict(state)
    elif algo in (DQN, DDQN):
        agent = (DDQNAgent if algo == DDQN else DQNAgent)(obs_dim, act_dim, config)
        agent.q_network.load_state_dict(state)
        agent.q_network.eval()
    elif algo == SAC:
        agent = SACAgent(obs_dim, act_dim, config)
        agent.load_state_dict(state)
    else:
        raise NotImplementedError(f"no checkpoint loader for algorithm {algo!r}")
    return agent.policy
