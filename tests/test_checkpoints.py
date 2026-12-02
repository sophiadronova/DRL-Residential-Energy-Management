"""Every algorithm's checkpoint reloads to a policy that acts exactly like the saved one."""
import numpy as np
import pytest
import torch

from agents.ddqn import DDQNAgent
from agents.dqn import DQNAgent
from agents.ppo import DEFAULT_CONFIG, PPOAgent
from agents.sac import SACAgent
from energy_env.constants import DDQN, DQN, PPO, SAC
from harness.checkpoints import (CHECKPOINT_KEYS, checkpoint_path, load_checkpoint, load_policy,
                                 save_checkpoint)

OBS_DIM = 7
SAC_CONFIG = {
    "hidden_sizes": [16, 16], "learning_rate": 0.001, "gamma": 0.99, "tau": 0.005, "batch_size": 8,
    "buffer_size": 100, "learning_starts": 8, "alpha": 0.2, "auto_entropy_tuning": True,
    "reward_scaling": 100.0, "device": "cpu",
}
DQN_CONFIG = {
    "hidden_sizes": [16, 16], "learning_rate": 0.001, "gamma": 0.99, "batch_size": 8,
    "replay_buffer_size": 100, "learning_starts": 8, "train_frequency": 4,
    "target_update_frequency": 10, "epsilon_start": 1.0, "epsilon_end": 0.05,
    "epsilon_decay_steps": 100, "max_grad_norm": 10.0,
}


def make_checkpoint(algo, tmp_path):
    torch.manual_seed(0)
    if algo == PPO:
        config = {**DEFAULT_CONFIG, "hidden_sizes": [16, 16]}
        agent, act_dim, state = PPOAgent(OBS_DIM, 1, config), 1, None
        state = agent.state_dict()
    elif algo == SAC:
        agent = SACAgent(OBS_DIM, 1, SAC_CONFIG)
        config, act_dim, state = SAC_CONFIG, 1, agent.state_dict()
    else:
        agent = (DDQNAgent if algo == DDQN else DQNAgent)(OBS_DIM, 3, DQN_CONFIG)
        config, act_dim, state = DQN_CONFIG, 3, agent.q_network.state_dict()
    checkpoint = {"algo": algo, "seed": 4, "obs_dim": OBS_DIM, "act_dim": act_dim, "config": dict(config),
                  "best_val_cost": 12.5, "best_step": 640, "state_dict": state}
    return agent, save_checkpoint(checkpoint, checkpoint_path(tmp_path, algo, 4))


@pytest.mark.parametrize("algo", [PPO, DQN, DDQN, SAC])
def test_reloaded_policy_matches_the_saved_agent(algo, tmp_path):
    agent, path = make_checkpoint(algo, tmp_path)
    assert path == tmp_path / "checkpoints" / f"{algo}_seed4.pt"
    reloaded = load_policy(path)
    rng = np.random.default_rng(1)
    for obs in rng.normal(size=(20, OBS_DIM)).astype(np.float32):
        assert np.allclose(reloaded(obs), agent.policy(obs))


@pytest.mark.parametrize("algo", [PPO, DQN, DDQN, SAC])
def test_checkpoint_keeps_its_metadata(algo, tmp_path):
    _, path = make_checkpoint(algo, tmp_path)
    checkpoint = load_checkpoint(path)
    assert set(CHECKPOINT_KEYS) <= set(checkpoint)
    assert checkpoint["algo"] == algo and checkpoint["seed"] == 4
    assert checkpoint["best_val_cost"] == 12.5 and checkpoint["best_step"] == 640


def test_save_refuses_an_incomplete_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="missing"):
        save_checkpoint({"algo": PPO, "seed": 0}, tmp_path / "bad.pt")


def test_load_refuses_a_file_that_is_not_a_checkpoint(tmp_path):
    torch.save({"weights": 1}, tmp_path / "other.pt")
    with pytest.raises(ValueError, match="not a checkpoint"):
        load_policy(tmp_path / "other.pt")


def test_load_says_when_an_algorithm_has_no_loader(tmp_path):
    checkpoint = {"algo": "a2c", "seed": 0, "obs_dim": OBS_DIM, "act_dim": 1, "config": {},
                  "best_val_cost": 1.0, "best_step": 1, "state_dict": {}}
    path = save_checkpoint(checkpoint, tmp_path / "a2c_seed0.pt")
    with pytest.raises(NotImplementedError, match="a2c"):
        load_policy(path)
