"""Full-split evaluation: run a policy through one episode and collect metrics + a trajectory."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .policies import idle_policy

from energy_env.constants import DISCRETE

# the metrics every run reports (all come from the env's episode summary, plus the extras below)
SUMMARY_KEYS = (
    "cost", "savings_pct", "idle_cost", "total_reward", "grid_import_kwh", "grid_export_kwh",
    "curtailed_kwh", "renewable_kwh", "renewable_used_kwh", "renewable_exported_kwh", "load_kwh",
    "battery_charge_kwh", "battery_discharge_kwh", "battery_cycles", "final_soc",
    "renewable_self_consumption", "renewable_utilization", "steps", "degradation_cost", "total_cost",
)


@dataclass
class EvalResult:
    summary: dict[str, float]
    trajectory: pd.DataFrame


def rollout(env, policy, seed: int = 0, start_index: int = 0) -> tuple[pd.DataFrame, dict]:
    """Run `policy(obs, env) -> action` for one full episode. Returns (trajectory, env summary)."""
    obs, _ = env.reset(seed=seed, options={"start_index": start_index})
    stamps = env.data.timestamps
    rows = []
    while True:
        action = policy(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        row = {k: v for k, v in info.items() if k != "episode"}
        row["action"] = int(action) if env.cfg.action_mode == DISCRETE else float(np.asarray(action).reshape(-1)[0])
        row["reward"] = reward
        if stamps is not None:
            row["timestamp"] = stamps[info["t"]]
        rows.append(row)
        if terminated or truncated:
            break
    cols = (["timestamp"] if stamps is not None else []) + ["t"]
    df = pd.DataFrame(rows)
    df = df[cols + [c for c in df.columns if c not in cols]]
    return df, info["episode"]


def evaluate(env, policy, seed: int = 0, start_index: int = 0, with_baseline: bool = True) -> EvalResult:
    """Evaluate a policy on an environment built by harness.splits.make_envs

      idle_cost / savings_pct : cost of never using the battery on the same hours, and the % saved
                                relative to it (positive = better than doing nothing)
      battery_cycles          : discharged energy / battery capacity, i.e. equivalent full cycles
      total_reward            : sum of rewards (= -cost * reward_scale)
    """
    traj, ep = rollout(env, policy, seed=seed, start_index=start_index)
    summary = dict(ep)
    summary["total_reward"] = float(traj["reward"].sum())
    summary["steps"] = int(len(traj))
    summary["battery_cycles"] = summary["battery_discharge_kwh"] / env.cfg.battery.capacity_kwh
    if with_baseline:
        _, idle = rollout(env, idle_policy, seed=seed, start_index=start_index)
        summary["idle_cost"] = idle["cost"]
        summary["savings_pct"] = (100.0 * (idle["cost"] - summary["cost"]) / idle["cost"]
                                  if idle["cost"] > 0 else float("nan"))
    else:
        summary["idle_cost"] = float("nan")
        summary["savings_pct"] = float("nan")
    summary = {k: float(v) for k, v in summary.items()}
    return EvalResult(summary, traj)
