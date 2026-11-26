
"""Compare SAC policies trained with different battery degradation penalties."""

import argparse
import json
import re
from pathlib import Path

import pandas as pd

from .plotting import (
    plot_degradation_cycles,
    plot_degradation_electricity_cost,
    plot_degradation_tradeoff,
)


RESULTS_DIR = Path("results/sac")
OUTPUT_DIR = Path("results/degradation")

REQUIRED_METRICS = ("cost", "battery_cycles", "battery_charge_kwh", "battery_discharge_kwh",)


def load_seed_summaries(run_id, coefficient):
    """Load validation summaries for one SAC experiment."""

    run_dir = RESULTS_DIR / run_id
    if not run_dir.is_dir():
        raise FileNotFoundError(f"SAC run not found: {run_dir}")

    rows = []

    for path in sorted(run_dir.glob("val_seed*_summary.json")):
        with path.open() as f:
            data = json.load(f)

        seed = int(path.stem.split("_")[1].replace("seed", ""))

        summary = data["summary"]

        missing = [key for key in REQUIRED_METRICS if key not in summary]
        if missing:
            raise ValueError(f"{path} is missing required metrics: {missing}")

        rows.append({
            "run_id": run_id,
            "coefficient": coefficient,
            "seed": seed,
            "electricity_cost": float(summary["cost"]),
            "battery_cycles": float(summary["battery_cycles"]),
            "charge_kwh": float(summary["battery_charge_kwh"]),
            "discharge_kwh": float(summary["battery_discharge_kwh"]),
        })

    if not rows:
        raise FileNotFoundError(f"No validation summaries found in {run_dir}")
    print(f"Loaded {len(rows)} seeds for λ={coefficient:g}: {run_id}")

    return rows


def aggregate_results(per_seed):
    """Calculate means, standard deviations, and changes relative to original SAC."""

    records = []

    for coefficient, group in per_seed.groupby("coefficient"):
        records.append({
            "coefficient": coefficient,
            "n_seeds": len(group),

            "cycles_mean": group["battery_cycles"].mean(),
            "cycles_std": group["battery_cycles"].std(),

            "electricity_mean": group["electricity_cost"].mean(),
            "electricity_std": group["electricity_cost"].std(),
        })

    comparison = (pd.DataFrame(records).sort_values("coefficient").reset_index(drop=True))

    # original SAC (no degradation penalty)
    baseline = comparison.loc[comparison["coefficient"] == 0.0].iloc[0]
    comparison["cycles_reduction_pct"] = 100 * (baseline["cycles_mean"] - comparison["cycles_mean"]) / baseline["cycles_mean"]
    comparison["electricity_increase_pct"] = 100 * (comparison["electricity_mean"] - baseline["electricity_mean"]) / baseline["electricity_mean"]
    return comparison


def main():
    parser = argparse.ArgumentParser(description="Plot SAC battery degradation experiments.")

    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="COEFFICIENT=RUN_ID",
        help="Associate a training coefficient with a SAC run ID.",
    )

    # parser.add_argument(
    #     "--reference-coefficient",
    #     type=float,
    #     default=0.01,
    #     help="Common wear coefficient for adjusted cost comparisons.",
    # )

    args = parser.parse_args()

    # if args.reference_coefficient < 0:
    #     parser.error("Reference coefficient must be nonnegative.")

    rows = []
    coefficients = set()

    for item in args.run:
        coefficient_str, separator, run_id = item.partition("=")
        if not separator or not run_id:
            parser.error(f"Invalid --run argument: {item}")

        coefficient = float(coefficient_str)
        if coefficient < 0 or coefficient in coefficients:
            parser.error(f"Invalid or duplicate coefficient: {coefficient}")

        coefficients.add(coefficient)
        rows.extend(load_seed_summaries(run_id, coefficient))

    per_seed = pd.DataFrame(rows)
    per_seed["throughput_kwh"] = (per_seed["charge_kwh"] + per_seed["discharge_kwh"])

    comparison = aggregate_results(per_seed)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    per_seed.to_csv(OUTPUT_DIR / "per_seed.csv",index=False,)
    comparison.to_csv(OUTPUT_DIR / "comparison.csv",index=False,)

    plot_degradation_cycles(comparison,OUTPUT_DIR / "battery_cycles.png",)
    plot_degradation_electricity_cost(comparison,OUTPUT_DIR / "electricity_cost.png",)
    plot_degradation_tradeoff(comparison,OUTPUT_DIR / "cost_vs_cycles.png",)

    print("\nSAC degradation comparison:")
    print(comparison.round(3).to_string(index=False))
    print(f"\nResults saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

# python -m harness.run_degradation --run 0.0=20261124_185237_329332 --run 0.005=20261124_202733_413206 --run 0.01=20261124_214217_537534 --run 0.015=20261126_083749_561568 --run 0.02=20261124_225659_400988