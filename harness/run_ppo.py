"""Each run saves its learning curves next to its results:
    results/<name>/<run_id>/<name>_curve_seed<N>.csv  
    results/<name>/<run_id>/<name>_learning_curves.png
    and the best-on-validation model of every seed:
    results/<name>/<run_id>/checkpoints/<name>_seed<N>.pt   (reload with load_policy)

    python -m harness ppo --config configs/algorithms/<your file>.json
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from agents.ppo import PPOAgent
from energy_env.constants import CONTINUOUS, PPO, PPO_PATH, SHARED_PATH

from .config import load_configs
from .evaluate import evaluate
from .results import aggregate
from .runner import run_experiment
from .splits import load_splits

HISTORY_COLUMNS = ("update", "steps", "train_episode_cost", "val_cost", "best_val_cost",
                   "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")


def train_ppo(train_env, val_env, seed, total_timesteps, config, eval_every_updates=5, log=print,
              history=None, checkpoint=None):
    """Train one PPO agent and return its best-on-validation deterministic policy.

    If `history` is a list, one dict per update is appended to it (columns: HISTORY_COLUMNS).
    val_cost is only measured every eval_every_updates updates and is NaN in between.
    If `checkpoint` is a dict, it is filled with the best-on-validation model (see save_checkpoint).
    """
    if train_env.cfg.action_mode != CONTINUOUS:
        raise ValueError("PPO uses the continuous action space; set action_mode to 'continuous'")

    agent = PPOAgent(train_env.observation_space.shape[0], train_env.action_space.shape[0], config)
    n_steps = agent.cfg["n_steps"]
    n_updates = max(1, total_timesteps // n_steps)

    obs, _ = train_env.reset(seed=seed)
    best_cost, best_state, best_step = float("inf"), agent.state_dict(), 0
    for update in range(1, n_updates + 1):
        agent.set_progress((update - 1) / n_updates)
        obs, episode_costs = agent.collect_rollout(train_env, obs)
        stats = agent.update()
        train_cost = sum(episode_costs) / len(episode_costs) if episode_costs else float("nan")

        val_cost = float("nan")
        if update % eval_every_updates == 0 or update == n_updates:
            val_cost = evaluate(val_env, agent.policy, seed=seed, with_baseline=False).summary["cost"]
            if val_cost < best_cost:
                best_cost, best_state, best_step = val_cost, agent.state_dict(), update * n_steps
            log(f"[ppo seed {seed}] update {update}/{n_updates} steps {update * n_steps} "
                f"train week cost {train_cost:.3f} | val cost {val_cost:.2f} (best {best_cost:.2f}) | "
                f"entropy {stats['entropy']:.3f} kl {stats['approx_kl']:.4f}")

        if history is not None:
            history.append({"update": update, "steps": update * n_steps, "train_episode_cost": train_cost,
                            "val_cost": val_cost,
                            "best_val_cost": best_cost if np.isfinite(best_cost) else float("nan"),
                            **stats})

    agent.load_state_dict(best_state)
    if checkpoint is not None:
        checkpoint.update({"algo": PPO, "seed": seed, "obs_dim": agent.obs_dim, "act_dim": agent.act_dim,
                           "config": dict(agent.cfg), "best_val_cost": float(best_cost),
                           "best_step": int(best_step), "state_dict": best_state})
    return agent.policy


def save_checkpoint(checkpoint: dict, path) -> Path:
    """Write one seed's best-on-validation model: the weights, the settings needed to rebuild the
    agent, and the validation cost and training step it was picked at."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, path)
    return path


def load_policy(path):
    """Rebuild the deterministic policy(obs, env) the harness evaluates from a saved checkpoint."""
    checkpoint = torch.load(path, weights_only=True)
    agent = PPOAgent(checkpoint["obs_dim"], checkpoint["act_dim"], checkpoint["config"])
    agent.load_state_dict(checkpoint["state_dict"])
    return agent.policy


def save_learning_curves(histories: dict, run_dir, name: str = PPO) -> Path:
    """Write one CSV per seed and one PNG with every seed's validation and training cost.

    histories maps seed -> list of rows from train_ppo. Returns the PNG path.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    frames = {}
    for seed, rows in histories.items():
        frames[seed] = pd.DataFrame(rows, columns=HISTORY_COLUMNS)
        frames[seed].to_csv(run_dir / f"{name}_curve_seed{seed}.csv", index=False)

    ink, muted, grid, line = "#1f2937", "#6b7280", "#e5e7eb", "#2563eb"
    panels = (("val_cost", "Validation cost (full year, GBP)"),
              ("train_episode_cost", "Training cost per episode (one week, GBP)"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)
    for ax, (column, title) in zip(axes, panels):
        for frame in frames.values():
            data = frame.dropna(subset=[column])
            ax.plot(data["steps"], data[column], color=line, alpha=0.28, linewidth=1)
        combined = pd.concat(frames.values()).dropna(subset=[column])
        mean = combined.groupby("steps")[column].mean()
        ax.plot(mean.index, mean.values, color=line, linewidth=2.2)
        ax.text(0.99, 0.98, f"bold = mean of {len(frames)} seeds, faint = each seed", transform=ax.transAxes,
                ha="right", va="top", fontsize=8, color=muted)
        ax.set_title(title, loc="left", fontsize=10, color=ink)
        ax.set_xlabel("environment steps", fontsize=9, color=muted)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=muted, labelsize=8, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(grid)
    fig.suptitle(f"{name}: learning curves", x=0.01, ha="left", fontsize=12, color=ink)
    fig.tight_layout()
    path = run_dir / f"{name}_learning_curves.png"
    fig.savefig(path)
    plt.close(fig)
    return path


def main(proto=None, algorithm_config=None, config_path=None):
    if proto is None or algorithm_config is None:
        proto, algorithm_config = load_configs(SHARED_PATH, config_path or PPO_PATH)

    settings = dict(algorithm_config[PPO])
    name = settings.pop("name", PPO)
    seeds = tuple(settings.pop("seeds", proto.seeds))
    total_timesteps = settings.pop("total_timesteps", proto.total_timesteps)
    eval_every = settings.pop("eval_every_updates", 5)
    proto = replace(proto, action_mode=CONTINUOUS, seeds=seeds, total_timesteps=total_timesteps)

    splits = load_splits(proto.data_path, proto.data_config())
    histories: dict[int, list] = {}
    checkpoints: dict[int, dict] = {}

    def train_fn(train_env, val_env, seed, steps, run_dir):
        histories[seed], checkpoints[seed] = [], {}
        return train_ppo(train_env, val_env, seed, steps, settings, eval_every, history=histories[seed],
                         checkpoint=checkpoints[seed])

    results = run_experiment(name, train_fn, proto, params={**settings, "eval_every_updates": eval_every},
                             splits=splits)

    run_dir = Path(proto.results_dir) / name / results["run_id"].iloc[0]
    plot_path = save_learning_curves(histories, run_dir, name)
    for seed, checkpoint in checkpoints.items():
        save_checkpoint(checkpoint, run_dir / "checkpoints" / f"{name}_seed{seed}.pt")
    pd.set_option("display.width", 200)
    print(aggregate(results).round(3).to_string(index=False))
    print(f"learning curves saved to {plot_path.parent}")
    print(f"best-on-validation models saved to {run_dir / 'checkpoints'}")


if __name__ == "__main__":
    main()
