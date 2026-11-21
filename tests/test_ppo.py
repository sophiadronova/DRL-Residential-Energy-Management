"""Tests for the PPO agent and its training loop."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

from agents.ppo import PPOAgent, compute_gae
from energy_env.constants import CONTINUOUS, DISCRETE
from harness import Protocol, evaluate, make_envs, run_experiment, splits_from_frame
from harness.checkpoints import load_policy, save_checkpoint
from harness.run_ppo import HISTORY_COLUMNS, main, save_learning_curves, train_ppo

TINY = {"n_steps": 128, "batch_size": 32, "n_epochs": 2, "hidden_sizes": [16, 16]}


def synthetic_frame(seed=5) -> pd.DataFrame:
    """Hourly frame using data/gb_household.csv, covering the train/val/test years."""
    rng = np.random.default_rng(seed)
    ts = pd.date_range("2016-01-01", "2019-12-31 23:00", freq="h", tz="UTC")
    hod = ts.hour.to_numpy()
    load = 0.3 + 0.15 * np.sin((hod - 6) / 24 * 2 * np.pi) + 0.03 * rng.random(len(ts))
    solar = np.clip(np.sin((hod - 6) / 12 * np.pi), 0, None) * (1.5 + rng.random(len(ts)))
    price = 0.05 + 0.03 * (hod >= 17) * (hod <= 20) - 0.02 * (hod <= 5) + 0.005 * rng.random(len(ts))
    return pd.DataFrame({"timestamp": ts, "load_kw": load, "solar_generation_kw": solar,
                         "price_current_per_kwh": price})


@pytest.fixture(scope="module")
def splits():
    return splits_from_frame(synthetic_frame())


class FixedHorizonEnv:
    """Stub environment. constant observation, reward -0.01, truncated every 3 steps."""

    def __init__(self, obs_dim=4):
        self.obs = np.zeros(obs_dim, dtype=np.float32)
        self.t = 0

    def reset(self, seed=None):
        self.t = 0
        return self.obs, {}

    def step(self, action):
        self.t += 1
        truncated = self.t % 3 == 0
        info = {"episode": {"cost": 0.03}} if truncated else {}
        return self.obs, -0.01, False, truncated, info


def test_gae_matches_hand_calculation():
    adv, ret = compute_gae([1, 1, 1], [0.5, 0.5, 0.5], [0, 0, 1], last_value=10.0, gamma=0.9, lam=0.8)
    a2 = 0.5                                  # last step ends the episode: no bootstrap
    a1 = (1 + 0.9 * 0.5 - 0.5) + 0.9 * 0.8 * a2
    a0 = (1 + 0.9 * 0.5 - 0.5) + 0.9 * 0.8 * a1
    np.testing.assert_allclose(adv, [a0, a1, a2], rtol=1e-6)
    np.testing.assert_allclose(ret, np.array([a0, a1, a2]) + 0.5, rtol=1e-6)


def test_gae_bootstraps_from_last_value_when_the_rollout_ends_mid_episode():
    adv, _ = compute_gae([1.0], [0.5], [0], last_value=2.0, gamma=0.9, lam=0.95)
    np.testing.assert_allclose(adv, [1.0 + 0.9 * 2.0 - 0.5], rtol=1e-6)


def test_time_limit_adds_bootstrap_to_the_reward_but_still_ends_the_episode():
    agent = PPOAgent(4, 1, {"n_steps": 6, "reward_scaling": 100.0, "gamma": 0.9, "hidden_sizes": [8]})
    with torch.no_grad():
        agent.net.critic[-1].bias.fill_(2.0)
    env = FixedHorizonEnv()
    obs, _ = env.reset()
    _, episode_costs = agent.collect_rollout(env, obs)
    np.testing.assert_allclose(agent.buffer.rewards, [-1, -1, 0.8, -1, -1, 0.8], rtol=1e-5)
    assert agent.buffer.dones.tolist() == [0, 0, 1, 0, 0, 1]  
    assert episode_costs == [0.03, 0.03]


def test_policy_is_deterministic_and_clipped_to_the_action_range():
    agent = PPOAgent(8, 1, {"hidden_sizes": [16]})
    obs = np.linspace(-1, 1, 8).astype(np.float32)
    a, b = agent.policy(obs), agent.policy(obs)
    assert a.shape == (1,) and a.dtype == np.float32 and np.array_equal(a, b)
    assert -1.0 <= float(a[0]) <= 1.0
    with torch.no_grad():
        agent.net.actor[-1].bias.fill_(5.0)  # an out-of-range mean must be clipped
    assert float(agent.policy(obs)[0]) == 1.0


def test_sampled_actions_vary_but_log_probs_are_finite():
    agent = PPOAgent(8, 1, {"hidden_sizes": [16]})
    obs = np.zeros(8, dtype=np.float32)
    samples = [agent.act(obs) for _ in range(20)]
    assert len({float(a[0]) for a, _, _ in samples}) > 1
    assert all(np.isfinite(lp) and np.isfinite(v) for _, lp, v in samples)


def test_update_changes_the_weights_and_reports_finite_stats(splits):
    env = make_envs(splits, action_mode=CONTINUOUS)["train"]
    agent = PPOAgent(env.observation_space.shape[0], 1, TINY)
    obs, _ = env.reset(seed=0)
    agent.collect_rollout(env, obs)
    before = agent.state_dict()
    stats = agent.update()
    after = agent.state_dict()
    assert any(not torch.equal(before[k], after[k]) for k in before)
    assert all(np.isfinite(v) for v in stats.values())
    assert 0.0 <= stats["clip_fraction"] <= 1.0


def test_learning_rate_anneals_to_zero(splits):
    agent = PPOAgent(8, 1, {"learning_rate": 1e-3})
    agent.set_progress(0.5)
    assert agent.optimizer.param_groups[0]["lr"] == pytest.approx(5e-4)
    agent.set_progress(1.0)
    assert agent.optimizer.param_groups[0]["lr"] == 0.0


def test_train_ppo_rejects_the_discrete_environment(splits):
    envs = make_envs(splits, action_mode=DISCRETE)
    with pytest.raises(ValueError):
        train_ppo(envs["train"], envs["val"], 0, 256, TINY)


def test_returned_policy_is_the_best_validation_checkpoint(splits):
    envs = make_envs(splits, action_mode=CONTINUOUS)
    lines = []
    policy = train_ppo(envs["train"], envs["val"], 0, 128 * 4, TINY, eval_every_updates=1, log=lines.append)
    assert len(lines) == 4
    best_logged = float(lines[-1].split("(best ")[1].split(")")[0])
    val_cost = evaluate(envs["val"], policy, with_baseline=False).summary["cost"]
    assert val_cost == pytest.approx(best_logged, abs=0.01)


def test_checkpoint_reloads_to_the_same_best_policy(splits, tmp_path):
    envs = make_envs(splits, action_mode=CONTINUOUS)
    checkpoint = {}
    policy = train_ppo(envs["train"], envs["val"], 2, 128 * 4, TINY, eval_every_updates=1, log=lambda line: None,
                       checkpoint=checkpoint)
    assert checkpoint["seed"] == 2 and checkpoint["best_step"] in (128, 256, 384, 512)
    path = save_checkpoint(checkpoint, tmp_path / "ckpt" / "ppo_seed2.pt")
    reloaded = load_policy(path)
    obs, _ = envs["val"].reset(seed=0)
    assert np.allclose(policy(obs, envs["val"]), reloaded(obs, envs["val"]))
    val_cost = evaluate(envs["val"], reloaded, with_baseline=False).summary["cost"]
    assert val_cost == pytest.approx(checkpoint["best_val_cost"], abs=0.01)


def test_ppo_runs_end_to_end_through_the_harness_and_saves_its_settings(splits, tmp_path):
    proto = Protocol(seeds=(0,), total_timesteps=256, action_mode=CONTINUOUS, results_dir=str(tmp_path))
    df = run_experiment("ppo", lambda tr, va, seed, steps, run_dir: train_ppo(tr, va, seed, steps, TINY, 1),
                        proto, params=TINY, splits=splits)
    assert df["algo"].tolist() == ["ppo"] and df["split"].tolist() == ["val"]
    assert np.isfinite(df["cost"]).all() and np.isfinite(df["savings_pct"]).all()
    saved = json.loads(next(tmp_path.rglob("val_seed0_summary.json")).read_text())
    assert saved["params"]["action_mode"] == CONTINUOUS
    assert saved["params"]["algorithm_params"]["n_steps"] == 128


def test_training_is_reproducible_for_a_seed(splits, tmp_path):
    costs = []
    for run in ("a", "b"):
        proto = Protocol(seeds=(3,), total_timesteps=256, action_mode=CONTINUOUS,
                         results_dir=str(tmp_path / run))
        df = run_experiment("ppo", lambda tr, va, seed, steps, run_dir: train_ppo(tr, va, seed, steps, TINY, 1),
                            proto, splits=splits)
        costs.append(df["cost"].iloc[0])
    assert costs[0] == costs[1]


def test_training_history_has_one_row_per_update(splits):
    envs = make_envs(splits, action_mode=CONTINUOUS)
    history = []
    train_ppo(envs["train"], envs["val"], 0, 128 * 4, TINY, eval_every_updates=2, log=lambda line: None,
              history=history)
    frame = pd.DataFrame(history)
    assert list(frame.columns) == list(HISTORY_COLUMNS)
    assert frame["update"].tolist() == [1, 2, 3, 4] and frame["steps"].tolist() == [128, 256, 384, 512]
    assert frame["val_cost"].isna().tolist() == [True, False, True, False]  # validated every 2nd update
    best = frame["best_val_cost"].dropna()
    assert best.is_monotonic_decreasing and best.iloc[-1] == frame["val_cost"].min()
    assert np.isfinite(frame[["policy_loss", "value_loss", "entropy", "approx_kl"]]).all().all()


def test_learning_curves_are_saved_as_csv_and_png(tmp_path):
    rows = [{"update": u, "steps": u * 100, "train_episode_cost": 1.0 / u,
             "val_cost": 80.0 - u if u % 2 == 0 else float("nan"), "best_val_cost": 80.0 - u,
             "policy_loss": 0.0, "value_loss": 0.1, "entropy": 0.5, "approx_kl": 0.001, "clip_fraction": 0.1}
            for u in range(1, 7)]
    png = save_learning_curves({0: rows, 1: rows}, tmp_path / "run", "ppo_demo")
    assert png.name == "ppo_demo_learning_curves.png" and png.stat().st_size > 1000
    for seed in (0, 1):
        saved = pd.read_csv(tmp_path / "run" / f"ppo_demo_curve_seed{seed}.csv")
        assert list(saved.columns) == list(HISTORY_COLUMNS) and len(saved) == 6


def test_main_names_the_run_and_saves_its_curves_next_to_the_results(tmp_path):
    csv = tmp_path / "household.csv"
    synthetic_frame().to_csv(csv, index=False)
    proto = Protocol(data_path=str(csv), results_dir=str(tmp_path / "results"))
    settings = {**TINY, "name": "ppo_tiny", "seeds": [0], "total_timesteps": 256, "eval_every_updates": 1}
    main(proto, {"ppo": settings})

    run_dir = next((tmp_path / "results" / "ppo_tiny").iterdir())  # results are labelled by the name
    assert (run_dir / "val_seed0_summary.json").exists()
    assert (run_dir / "ppo_tiny_curve_seed0.csv").exists()
    assert (run_dir / "ppo_tiny_learning_curves.png").exists()
    assert (run_dir / "checkpoints" / "ppo_tiny_seed0.pt").exists()
    saved = json.loads((run_dir / "val_seed0_summary.json").read_text())
    assert saved["algo"] == "ppo_tiny" and "name" not in saved["params"]["algorithm_params"]
