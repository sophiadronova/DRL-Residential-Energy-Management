"""Run many PPO settings back to back and compare them (local helper, not committed).

Everything here is judged on the VALIDATION year only: the script never scores the test year, so it
is safe to run as often as you like. Each variant is a normal `python -m harness ppo` run with its own
name, so its results and learning curves land in results/<name>/<run_id>/ and never overwrite anything.

Examples (run from the project folder):
    python ppo_sweep.py --dry-run                      # show the plan and a time estimate, run nothing
    python ppo_sweep.py                                # all hand-picked variants, 3 seeds each
    python ppo_sweep.py --only ppo_ent001 ppo_h128     # just these
    python ppo_sweep.py --random 8                     # 8 randomly sampled settings
    python ppo_sweep.py --seeds 0 1 2 3 4 --timesteps 200000

Finished variants are skipped on a re-run (use --rerun to redo them), so an interrupted sweep can be
resumed. A comparison table is printed at the end and saved to results/ppo_sweeps/.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import time
import traceback
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import pandas as pd

from energy_env.constants import PPO, PPO_PATH, SHARED_PATH, VAL
from harness.config import load_configs
from harness.results import aggregate, latest_runs, load_summaries
from harness.run_ppo import main as run_ppo

# Hand-picked variants: ONE change from the base settings each, so a difference is easy to explain.
VARIANTS = {
    "ppo_ent001": {"ent_coef": 0.01},                    # more exploration
    "ppo_ent003": {"ent_coef": 0.003},
    "ppo_nsteps4096": {"n_steps": 4096},                 # longer rollouts, fewer updates
    "ppo_nsteps1024": {"n_steps": 1024},
    "ppo_lr1e3": {"learning_rate": 1e-3},
    "ppo_lr1e4": {"learning_rate": 1e-4},
    "ppo_h128": {"hidden_sizes": [128, 128]},
    "ppo_gamma097": {"gamma": 0.97},                     # the discount Sophia's DQN uses
    "ppo_clip01": {"clip_range": 0.1},
    "ppo_rscale10": {"reward_scaling": 10.0},
    "ppo_epochs5": {"n_epochs": 5},
    "ppo_batch128": {"batch_size": 128},
    # Round 2: combinations of the round-1 winners (higher learning rate, shorter rollouts)
    "ppo_lr1e3_n1024": {"learning_rate": 1e-3, "n_steps": 1024},
    "ppo_lr2e3": {"learning_rate": 2e-3},
    "ppo_lr1e3_ent003": {"learning_rate": 1e-3, "ent_coef": 0.003},
}

# Ranges for --random
RANDOM_SPACE = {
    "learning_rate": lambda rng: 10 ** rng.uniform(-4, -2.7),   # 1e-4 .. 2e-3 (log-uniform)
    "ent_coef": lambda rng: rng.choice([0.0, 0.003, 0.01]),
    "n_steps": lambda rng: rng.choice([1024, 2048, 4096]),
    "hidden_sizes": lambda rng: rng.choice([[64, 64], [128, 128], [64, 64, 64]]),
    "gamma": lambda rng: rng.choice([0.97, 0.99]),
    "clip_range": lambda rng: rng.choice([0.1, 0.2]),
    "reward_scaling": lambda rng: rng.choice([10.0, 100.0]),
}


def random_variants(count: int, search_seed: int) -> dict:
    rng = random.Random(search_seed)
    out = {}
    for i in range(1, count + 1):
        settings = {key: draw(rng) for key, draw in RANDOM_SPACE.items()}
        settings["learning_rate"] = float(f"{settings['learning_rate']:.2e}")
        out[f"ppo_rs{search_seed}_{i:02d}"] = settings
    return out


def already_done(results_dir: Path, name: str, seeds) -> bool:
    """True if some run of `name` already has a validation result for every requested seed."""
    folder = results_dir / name
    if not folder.exists():
        return False
    return any(all((run / f"val_seed{s}_summary.json").exists() for s in seeds)
               for run in folder.iterdir() if run.is_dir())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run many PPO settings on the validation year and compare them")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="seeds per variant (default 0 1 2)")
    parser.add_argument("--timesteps", type=int, default=None,
                        help="training steps per run (default: the value in configs/algorithms/ppo.json)")
    parser.add_argument("--only", nargs="+", default=None, help="run only these named variants")
    parser.add_argument("--random", type=int, default=0, metavar="N", help="add N randomly sampled variants")
    parser.add_argument("--search-seed", type=int, default=0, help="seed for --random sampling")
    parser.add_argument("--results-dir", default=None, help="where results go (default: results_dir from shared.json)")
    parser.add_argument("--rerun", action="store_true", help="redo variants that already have results")
    parser.add_argument("--dry-run", action="store_true", help="print the plan and stop")
    parser.add_argument("--minutes-per-seed", type=float, default=2.5,
                        help="rough time per seed at 200k steps, only used for the estimate")
    args = parser.parse_args()

    proto, algorithm_config = load_configs(SHARED_PATH, PPO_PATH)
    base = dict(algorithm_config[PPO])
    steps = args.timesteps or base.get("total_timesteps", proto.total_timesteps)
    proto = replace(proto, eval_splits=(VAL,),  # the sweep never touches the test year
                    results_dir=args.results_dir or proto.results_dir)
    results_dir = Path(proto.results_dir)

    variants = dict(VARIANTS)
    if args.random:
        variants.update(random_variants(args.random, args.search_seed))
    if args.only:
        unknown = [n for n in args.only if n not in variants]
        if unknown:
            parser.error(f"unknown variants {unknown}; choose from {sorted(variants)}")
        variants = {n: variants[n] for n in args.only}

    todo = {n: v for n, v in variants.items() if args.rerun or not already_done(results_dir, n, args.seeds)}
    skipped = [n for n in variants if n not in todo]
    estimate = len(todo) * len(args.seeds) * args.minutes_per_seed * steps / 200_000

    print(f"{len(todo)} variant(s) to run x {len(args.seeds)} seed(s) x {steps} steps  "
          f"(~{estimate:.0f} min at {args.minutes_per_seed} min per seed per 200k steps)")
    if skipped:
        print(f"already done, skipping: {', '.join(skipped)}")
    for name, override in todo.items():
        print(f"  {name}: {json.dumps(override)}")
    if args.dry_run or not todo:
        return

    failures, started = {}, time.time()
    for i, (name, override) in enumerate(todo.items(), 1):
        print(f"\n===== [{i}/{len(todo)}] {name} {json.dumps(override)} =====", flush=True)
        settings = {**base, **override, "name": name, "seeds": list(args.seeds), "total_timesteps": steps}
        try:
            run_ppo(proto, {PPO: settings})
        except Exception:  # keep sweeping; report at the end
            failures[name] = traceback.format_exc()
            print(f"!! {name} failed:\n{failures[name]}", flush=True)
        print(f"-- elapsed {(time.time() - started) / 60:.1f} min", flush=True)

    # Comparison: every variant of this sweep, plus the earlier default run and the baselines if present.
    table = load_summaries(results_dir)
    keep = set(variants) | {PPO, "rule_based_continuous", "rule_based_discrete", "idle"}
    table = table[table["algo"].isin(keep) & (table["split"] == VAL)]
    if table.empty:
        print("no results to compare")
        return
    summary = aggregate(latest_runs(table))
    summary = summary.sort_values("cost_mean").reset_index(drop=True)
    columns = ["algo", "n_seeds", "cost_mean", "cost_std", "savings_pct_mean", "savings_pct_std",
               "battery_cycles_mean"]
    pd.set_option("display.width", 200)
    print("\nValidation results (best first; validation year only):")
    print(summary[columns].round(3).to_string(index=False))

    out_dir = results_dir / "ppo_sweeps"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"ppo_sweep_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    summary[columns].to_csv(out, index=False)
    print(f"\ncomparison saved to {out}")
    if failures:
        print(f"\nFAILED: {', '.join(failures)}")


if __name__ == "__main__":
    main()
