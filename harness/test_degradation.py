"""Evaluate SAC degradation experiments on the held-out 2019 test set."""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from agents.sac import SACAgent
from energy_env.config import EnvConfig
from energy_env.env import EnergyManagementEnv
from energy_env.constants import (CONTINUOUS, TRAIN, TEST, SAC, SHARED_PATH, SAC_PATH,)

from .config import load_configs
from .splits import load_splits
from .evaluate import evaluate
from .checkpoints import load_policy
from .test import make_test_env
from .checkpoints import checkpoint_path
from .plotting import (
    plot_degradation_cycles,
    plot_degradation_electricity_cost,
    plot_degradation_tradeoff,
)

OUTPUT_DIR = Path("results/degradation")

def load_results(run_id, coefficient, proto, splits, seeds):
    """Evaluate the best saved SAC checkpoint for each seed."""
    run_dir = Path(proto.results_dir) / SAC / run_id

    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run not found: {run_dir}")

    rows = []

    for seed in seeds:
        path = checkpoint_path(run_dir, SAC, seed)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        policy = load_policy(path)
        test_env = make_test_env(proto, splits, CONTINUOUS)
        assert (test_env.cfg.battery.degradation_cost_per_kwh == 0.0)

        result = evaluate(test_env, policy, seed=seed)
        summary = result.summary
        rows.append({
            "coefficient": coefficient,
            "run_id": run_id,
            "seed": seed,
            "electricity_cost": float(summary["cost"]),
            "battery_cycles": float(summary["battery_cycles"]),
            "charge_kwh": float(summary["battery_charge_kwh"]),
            "discharge_kwh": float(summary["battery_discharge_kwh"]),
            "savings_pct": float(summary["savings_pct"]),
        })

        print(
            f"λ={coefficient:g} | Seed {seed} | "
            f"Cost £{summary['cost']:.3f} | "
            f"Cycles {summary['battery_cycles']:.3f}"
        )
        test_env.close()
    return rows


def aggregate_results(per_seed):
    """Aggregate test metrics and compare against original SAC."""

    records = []

    for coefficient, group in per_seed.groupby("coefficient"):
        records.append({
            "coefficient": coefficient,
            "n_seeds": len(group),
            "electricity_mean": group["electricity_cost"].mean(),
            "electricity_std": group["electricity_cost"].std(),
            "cycles_mean": group["battery_cycles"].mean(),
            "cycles_std": group["battery_cycles"].std(),
            "savings_mean": group["savings_pct"].mean(),
            "savings_std": group["savings_pct"].std(),
        })

    comparison = (pd.DataFrame(records).sort_values("coefficient").reset_index(drop=True))
    baseline = comparison.loc[comparison["coefficient"] == 0.0].iloc[0]
    comparison["cycles_reduction_pct"] = 100.0 * (baseline["cycles_mean"] - comparison["cycles_mean"]) / baseline["cycles_mean"]
    comparison["electricity_increase_pct"] = 100.0 * (comparison["electricity_mean"] - baseline["electricity_mean"]) / baseline["electricity_mean"]
    
    return comparison


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="COEFFICIENT=RUN_ID",
    )

    args = parser.parse_args()

    proto, configs = load_configs(SHARED_PATH, SAC_PATH)
    splits = load_splits(proto.data_path, proto.data_config())

    seeds = tuple(configs[SAC]["seeds"])
    rows = []
    seen = set()

    for item in args.run:
        coefficient_text, sep, run_id = item.partition("=")
        if not sep or not run_id:
            parser.error(f"Invalid --run: {item}")

        coefficient = float(coefficient_text)
        if coefficient in seen:
            parser.error(f"Duplicate coefficient: {coefficient}")

        seen.add(coefficient)
        rows.extend(load_results(run_id,coefficient,proto,splits,seeds,))

    per_seed = pd.DataFrame(rows)
    comparison = aggregate_results(per_seed)

    output_dir = OUTPUT_DIR / "test"
    output_dir.mkdir(parents=True, exist_ok=True)

    per_seed.to_csv(output_dir / "per_seed.csv",index=False,)
    comparison.to_csv(output_dir / "comparison.csv",index=False,)

    plot_degradation_cycles(comparison,output_dir / "battery_cycles.png",)
    plot_degradation_electricity_cost(comparison,output_dir / "electricity_cost.png",)
    plot_degradation_tradeoff(comparison,output_dir / "cost_vs_cycles.png",)

    print("\n2019 test results:")
    print(comparison.round(3).to_string(index=False))
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()

# python -m harness.test_degradation    --run 0.0=20261124_185237_329332     --run 0.005=20261124_202733_413206     --run 0.01=20261124_214217_537534     --run 0.015=20261126_083749_561568 --run 0.02=20261124_225659_400988

