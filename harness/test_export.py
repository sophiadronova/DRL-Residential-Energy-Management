
"""Evaluate SAC grid export experiments on the held-out 2019 test set."""

import argparse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from energy_env.constants import CONTINUOUS, SAC, SOLAR, SHARED_PATH, SAC_PATH

from .config import load_configs
from .splits import load_splits
from .evaluate import evaluate
from .checkpoints import load_policy
from .test import make_test_env
from .checkpoints import checkpoint_path

from .plotting import plot_export_cost, plot_export_cycles,plot_export_energy


OUTPUT_DIR = Path("results/grid_export")


def load_results(run_id, allow_export, proto, splits, seeds):
    """Evaluate the best saved SAC checkpoint for each seed."""

    run_dir = Path(proto.results_dir) / SAC / run_id

    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run not found: {run_dir}")

    test_proto = replace(
        proto,
        action_mode=CONTINUOUS,
        renewable_sources=(SOLAR,),
        env_kwargs={
            **proto.env_kwargs,
            "allow_export": allow_export,
        },
    )

    rows = []

    for seed in seeds:
        path = checkpoint_path(run_dir, SAC, seed)
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")

        policy = load_policy(path)
        test_env = make_test_env(test_proto, splits, CONTINUOUS)

        assert test_env.cfg.allow_export == allow_export

        try:
            result = evaluate(test_env, policy, seed=seed)
            summary = result.summary

            rows.append({
                "allow_export": allow_export,
                "run_id": run_id,
                "seed": seed,
                "cost": float(summary["cost"]),
                "battery_cycles": float(summary["battery_cycles"]),
                "grid_import_kwh": float(summary["grid_import_kwh"]),
                "grid_export_kwh": float(summary["grid_export_kwh"]),
                "curtailed_kwh": float(summary["curtailed_kwh"]),
                "charge_kwh": float(summary["battery_charge_kwh"]),
                "discharge_kwh": float(summary["battery_discharge_kwh"]),
                "renewable_self_consumption": float(
                    summary["renewable_self_consumption"]
                ),
                "renewable_utilization": float(
                    summary["renewable_utilization"]
                ),
                "idle_cost": float(summary["idle_cost"]),
            })

            print(
                f"Export={allow_export} | Seed {seed} | "
                f"Cost £{summary['cost']:.3f} | "
                f"Cycles {summary['battery_cycles']:.3f} | "
                f"Grid export {summary['grid_export_kwh']:.3f} kWh"
            )

        finally:
            test_env.close()

    return rows


def aggregate_results(per_seed):
    """Aggregate test metrics across seeds for each export configuration."""

    metrics = (
        "cost",
        "battery_cycles",
        "grid_import_kwh",
        "grid_export_kwh",
        "curtailed_kwh",
        "charge_kwh",
        "discharge_kwh",
        "renewable_self_consumption",
        "renewable_utilization",
        "idle_cost",
    )

    records = []

    for allow_export, group in per_seed.groupby("allow_export"):
        record = {
            "allow_export": allow_export,
            "n_seeds": len(group),
        }

        for metric in metrics:
            record[f"{metric}_mean"] = group[metric].mean()
            record[f"{metric}_std"] = group[metric].std()

        records.append(record)

    comparison = (
        pd.DataFrame(records)
        .sort_values("allow_export")
        .reset_index(drop=True)
    )

    comparison["improvement_over_idle"] = (
        comparison["idle_cost_mean"] - comparison["cost_mean"]
    )

    return comparison


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="ALLOW_EXPORT=RUN_ID",
        help="Use false=RUN_ID or true=RUN_ID",
    )

    args = parser.parse_args()

    proto, configs = load_configs(SHARED_PATH, SAC_PATH)

    # Both experiments use solar generation only.
    proto = replace(
        proto,
        action_mode=CONTINUOUS,
        renewable_sources=(SOLAR,),
    )

    splits = load_splits(
        proto.data_path,
        proto.data_config(),
    )

    seeds = tuple(configs[SAC]["seeds"])
    rows = []
    seen = set()

    for item in args.run:
        export_text, sep, run_id = item.partition("=")

        if not sep or not run_id:
            parser.error(f"Invalid --run: {item}")

        if export_text.lower() not in ("true", "false"):
            parser.error(
                f"Invalid export setting: {export_text}. "
                "Use true or false."
            )

        allow_export = export_text.lower() == "true"

        if allow_export in seen:
            parser.error(
                f"Duplicate export configuration: {allow_export}"
            )

        seen.add(allow_export)

        rows.extend(
            load_results(
                run_id,
                allow_export,
                proto,
                splits,
                seeds,
            )
        )

    per_seed = pd.DataFrame(rows)
    comparison = aggregate_results(per_seed)

    output_dir = OUTPUT_DIR / "test"
    output_dir.mkdir(parents=True, exist_ok=True)

    per_seed.to_csv(output_dir / "per_seed.csv",index=False,)
    comparison.to_csv(output_dir / "comparison.csv",index=False,)

    plot_export_cost(comparison, output_dir / "export_cost.png")
    plot_export_cycles(comparison, output_dir / "export_cycles.png")
    plot_export_energy(comparison, output_dir / "export_energy.png")

    print("\n2019 grid export test results:")
    print(comparison.round(3).to_string(index=False))
    print(f"\nResults saved to: {output_dir}")


if __name__ == "__main__":
    main()

# python -m harness.test_export \
#     --run false=20261126_223816_506720 \
#     --run true=20261127_011333_800023