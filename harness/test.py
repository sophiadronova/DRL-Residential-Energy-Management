"""Evaluate selected best-validation checkpoints and fixed baselines on 2019.

Run as `python -m harness.test` after copying this file to `harness/test.py`.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

from agents.dqn import DQNAgent
from agents.ddqn import DDQNAgent
from agents.ppo import PPOAgent
from agents.sac import SACAgent
from agents.rule_based_cont import RuleBasedContinuous
from agents.rule_based_disc import RuleBasedDiscrete
from energy_env import BatteryConfig
from energy_env.constants import (
    BASELINES_PATH, BATTERY, CONTINUOUS, DDQN, DISCRETE, DQN,
    PPO, RULE_BASED_CONTINUOUS, RULE_BASED_DISCRETE, SAC,
    SHARED_PATH, TEST, IDLE, RANDOM
)

from . import idle_policy, make_random_policy, price_thresholds, rule_based_factory
from .config import load_configs
from .evaluate import evaluate
from .runner import set_seed
from .splits import load_splits, make_envs
from .plotting import load_validation_results, plot_test_results


ACTION_MODES = {DQN: DISCRETE, DDQN: DISCRETE, PPO: CONTINUOUS, SAC: CONTINUOUS}
BASELINE_NAMES = (IDLE, RANDOM, RULE_BASED_DISCRETE, RULE_BASED_CONTINUOUS)
# These quantile pairs were selected before examining the 2019 test set.
RULE_QUANTILES = {
    RULE_BASED_DISCRETE: (0.15, 0.85),
    RULE_BASED_CONTINUOUS: (0.30, 0.70),
}


def make_test_env(proto, splits, action_mode):
    kwargs = dict(proto.env_kwargs)
    if proto.battery is not None:
        kwargs[BATTERY] = proto.battery
    envs = make_envs(
        splits,
        action_mode=action_mode,
        train_episode_len=proto.train_episode_len,
        **kwargs,
    )
    return envs[TEST]


def load_policy(algo, checkpoint_path, test_env, expected_seed):
    """Reconstruct a model from the saved checkpoint, without training."""
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    if checkpoint.get("algo") != algo:
        raise ValueError(f"{checkpoint_path}: expected algorithm {algo!r}")
    if int(checkpoint.get("seed", -1)) != expected_seed:
        raise ValueError(f"{checkpoint_path}: expected seed {expected_seed}")

    obs_dim = int(checkpoint["obs_dim"])
    act_dim = int(checkpoint["act_dim"])
    expected_obs_dim = test_env.observation_space.shape[0]
    expected_act_dim = (
        test_env.action_space.n if algo in (DQN, DDQN)
        else test_env.action_space.shape[0]
    )
    if (obs_dim, act_dim) != (expected_obs_dim, expected_act_dim):
        raise ValueError(
            f"{algo} seed {expected_seed}: checkpoint dimensions "
            f"{(obs_dim, act_dim)} != test environment "
            f"{(expected_obs_dim, expected_act_dim)}"
        )

    config = checkpoint["config"]
    if algo == DQN:
        agent = DQNAgent(obs_dim=obs_dim, act_dim=act_dim, config=config)
        agent.q_network.load_state_dict(checkpoint["state_dict"])
        agent.q_network.eval()
    elif algo == DDQN:
        agent = DDQNAgent(obs_dim=obs_dim, act_dim=act_dim, config=config)
        agent.q_network.load_state_dict(checkpoint["state_dict"])
        agent.q_network.eval()
    elif algo == PPO:
        agent = PPOAgent(obs_dim, act_dim, config)
        agent.load_state_dict(checkpoint["state_dict"])
    elif algo == SAC:
        agent = SACAgent(obs_dim=obs_dim, act_dim=act_dim, config=config)
        agent.load_state_dict(checkpoint["state_dict"])
    else:
        raise ValueError(f"Unknown algorithm: {algo}")

    return agent.policy


def run_learned(algo, source_run_id, proto, splits, output_dir):
    rows = []
    checkpoint_dir = Path(proto.results_dir) / algo / source_run_id / "checkpoints"
    for seed in range(5):
        checkpoint_file = checkpoint_dir / f"{algo}_seed{seed}.pt"
        if not checkpoint_file.is_file():
            raise FileNotFoundError(checkpoint_file)

        set_seed(seed)
        env = make_test_env(proto, splits, ACTION_MODES[algo])
        policy = load_policy(algo, checkpoint_file, env, seed)
        with torch.inference_mode():
            result = evaluate(env, policy, seed=seed)

        rows.append({
            "algo": algo, "seed": seed, "split": TEST,
            "source_run_id": source_run_id,
            "checkpoint": str(checkpoint_file),
            **result.summary,
        })
        algo_dir = output_dir / algo
        algo_dir.mkdir(parents=True, exist_ok=True)
        result.trajectory.to_csv(
            algo_dir / f"{algo}_seed{seed}_trajectory.csv", index=False
        )
        print(f"{algo} seed {seed}: cost={result.summary['cost']:.3f}")
    return rows


def run_baselines(proto, splits, output_dir):
    # Load baseline seed counts; keep the same splits/environment configuration.
    _, baseline_config = load_configs(SHARED_PATH, BASELINES_PATH)
    rows = []
    battery = proto.battery or BatteryConfig()

    for algo in BASELINE_NAMES:
        action_mode = CONTINUOUS if algo == RULE_BASED_CONTINUOUS else DISCRETE
        seeds = baseline_config[algo]["seeds"]

        for seed in seeds:
            set_seed(seed)
            env = make_test_env(proto, splits, action_mode)

            if algo == IDLE:
                policy = idle_policy
            elif algo == RANDOM:
                policy = make_random_policy(seed)
            else:
                low_q, high_q = RULE_QUANTILES[algo]
                # price_thresholds must use training prices, not test prices.
                low, high = price_thresholds(splits, low_q, high_q)
                if algo == RULE_BASED_DISCRETE:
                    policy_factory = rule_based_factory(
                        RuleBasedDiscrete, low, high
                    )
                else:
                    policy_factory = rule_based_factory(
                        RuleBasedContinuous, low, high,
                        max_power_kw=battery.max_power_kw,
                    )
                policy = policy_factory(seed)

            result = evaluate(env, policy, seed=seed)
            rows.append({
                "algo": algo, "seed": seed, "split": TEST,
                "source_run_id": "fixed_baseline",
                "checkpoint": "",
                **result.summary,
            })

            algo_dir = output_dir / algo
            algo_dir.mkdir(parents=True, exist_ok=True)
            result.trajectory.to_csv(
                algo_dir / f"{algo}_seed{seed}_trajectory.csv", index=False
            )
            print(f"{algo} seed {seed}: cost={result.summary['cost']:.3f}")
    return rows


def summarize(results):
    summary = results.groupby("algo", sort=False).agg(
        n_seeds=("seed", "nunique"),
        cost_mean=("cost", "mean"),
        cost_std=("cost", "std"),
        savings_pct_mean=("savings_pct", "mean"),
        savings_pct_std=("savings_pct", "std"),
        battery_cycles_mean=("battery_cycles", "mean"),
        battery_cycles_std=("battery_cycles", "std"),
    ).reset_index()

    costs = summary.set_index("algo")["cost_mean"].to_dict()
    reference = {
        DQN: RULE_BASED_DISCRETE,
        DDQN: RULE_BASED_DISCRETE,
        PPO: RULE_BASED_CONTINUOUS,
        SAC: RULE_BASED_CONTINUOUS,
    }
    summary["improvement_vs_rule_based_pct"] = summary.apply(
        lambda row: (
            100 * (costs[reference[row["algo"]]] - row["cost_mean"])
            / costs[reference[row["algo"]]]
        ) if row["algo"] in reference else float("nan"),
        axis=1,
    )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-id", action="append", default=[], metavar="ALGO=RUN_ID",
        help="Selected validation run ID, e.g. dqn=20261121_143817_979966",
    )
    args = parser.parse_args()
    selected = {}
    for spec in args.run_id:
        if "=" not in spec:
            parser.error(f"Expected ALGO=RUN_ID, received {spec!r}")
        algo, run_id = spec.split("=", 1)
        if algo not in ACTION_MODES or not run_id or algo in selected:
            parser.error(f"Invalid or duplicate algorithm/run ID: {spec!r}")
        selected[algo] = run_id

    proto, _ = load_configs(SHARED_PATH, BASELINES_PATH)
    splits = load_splits(proto.data_path, proto.data_config())
    output_dir = Path(proto.results_dir) / "test_eval"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = run_baselines(proto, splits, output_dir)
    for algo, run_id in selected.items():
        rows.extend(run_learned(algo, run_id, proto, splits, output_dir))

    results = pd.DataFrame(rows)
    results.to_csv(output_dir / "test_per_seed.csv", index=False)

    summary = summarize(results)
    summary.to_csv(output_dir / "test_comparison.csv", index=False)

    validation_results = load_validation_results(
        proto.results_dir,
        selected,
        BASELINE_NAMES,
    )

    plot_test_results(
        test_results=results,
        validation_results=validation_results,
        output_dir=output_dir,
    )

    print("\nTest comparison:")
    print(summary.round(3).to_string(index=False))
    print(f"\nSaved to {output_dir}")


if __name__ == "__main__":
    main()