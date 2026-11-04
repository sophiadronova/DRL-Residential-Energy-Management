"""One shared results format so plots and tables work for every algorithm"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .evaluate import EvalResult


def _base(results_dir, algo: str, split: str, seed: int) -> Path:
    # return Path(results_dir) / algo / f"{split}_seed{seed}"
    return Path(results_dir) / f"{split}_seed{seed}"


def save_result(result: EvalResult, algo: str, split: str, seed: int,
                params: dict | None = None, results_dir: str = "results") -> Path:
    base = _base(results_dir, algo, split, seed)
    base.parent.mkdir(parents=True, exist_ok=True)
    payload = {"algo": algo, "split": split, "seed": int(seed), "params": params or {},
               "summary": result.summary}
    Path(f"{base}_summary.json").write_text(json.dumps(payload, indent=2, default=float))
    result.trajectory.to_csv(f"{base}_trajectory.csv", index=False)
    return base.parent


def load_trajectory(algo: str, split: str, seed: int, results_dir: str = "results") -> pd.DataFrame:
    path = Path(f"{_base(results_dir, algo, split, seed)}_trajectory.csv")
    has_time = "timestamp" in pd.read_csv(path, nrows=0).columns
    return pd.read_csv(path, parse_dates=["timestamp"] if has_time else None)


def load_summaries(results_dir: str = "results") -> pd.DataFrame:
    """Every saved result as one row: algo, run_id, split, seed + all summary metrics.

    run_id tells separate calls of run_experiment apart (it is the run's folder name, so older
    results saved without one still get a run_id)."""
    rows = []
    for path in sorted(Path(results_dir).rglob("*_summary.json")):
        payload = json.loads(path.read_text())
        run_id = payload["params"].get("run_id", path.parent.name)
        rows.append({"algo": payload["algo"], "run_id": run_id, "split": payload["split"],
                     "seed": payload["seed"], **payload["summary"]})
    return pd.DataFrame(rows)


def latest_runs(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only the most recent run of each algorithm (run ids are timestamps, so the largest is latest)."""
    if df.empty:
        return df
    return df[df["run_id"] == df.groupby("algo")["run_id"].transform("max")].reset_index(drop=True)


def aggregate(df: pd.DataFrame, metrics=("cost", "savings_pct", "grid_import_kwh", "curtailed_kwh",
                                        "renewable_self_consumption", "battery_cycles")) -> pd.DataFrame:
    """Mean, std and number of seeds for each run (algo + run_id) and split.

    Grouping by run_id keeps separate runs of the same algorithm apart, so rerunning an algorithm
    never inflates n_seeds or blends two runs into one average. Use latest_runs() first to keep one
    run per algorithm."""
    if df.empty:
        return df
    g = df.groupby(["algo", "run_id", "split"])
    out = g[list(metrics)].agg(["mean", "std"])
    out.columns = [f"{m}_{s}" for m, s in out.columns]
    out.insert(0, "n_seeds", g.size())
    return out.reset_index()
