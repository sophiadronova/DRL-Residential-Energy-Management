"""Train and evaluate DDQN using the shared experiment harness."""

from pathlib import Path
from dataclasses import replace

from agents.ddqn import DDQNAgent
from energy_env.constants import DISCRETE, SHARED_PATH, DDQN_PATH, DDQN

from .config import load_configs
from .runner import run_experiment
from .splits import load_splits
from .run_dqn import (
    train_dqn,
    save_aggregate_summary,
    save_learning_curves,
)


def main():

    proto, configs = load_configs(
        SHARED_PATH,
        DDQN_PATH,
    )

    config = configs[DDQN]

    proto = replace(
        proto,
        action_mode=DISCRETE,
        seeds=tuple(config["seeds"]),
        total_timesteps=config["total_timesteps"],
    )

    splits = load_splits(
        proto.data_path,
        proto.data_config(),
    )

    run_dir_path = None

    def train_fn(train_env, val_env, seed, total_timesteps, run_dir):
        nonlocal run_dir_path

        if run_dir_path is None:
            run_dir_path = Path(run_dir)
        elif run_dir_path != Path(run_dir):
            raise ValueError("Expected all seeds to share one run directory.")

        return train_dqn(
            train_env,
            val_env,
            seed,
            total_timesteps,
            config,
            Path(run_dir),
            agent_class=DDQNAgent,
            algo=DDQN,
        )

    results = run_experiment(
        algo=DDQN,
        train_fn=train_fn,
        protocol=proto,
        params=config,
        splits=splits,
    )

    if run_dir_path is None:
        raise RuntimeError("No training run directory was created.")

    plot_path = save_learning_curves(
        run_dir_path,
        proto.seeds,
        name=DDQN,
    )

    print(f"Learning curves saved to {plot_path.parent}")

    print(results.round(3).to_string(index=False))

    summary = save_aggregate_summary(
        results,
        run_dir_path,
        split="val",
    )

    cost_summary = summary.set_index("metric").loc["cost"]

    print("\nDDQN validation cost across seeds:")
    print(f"Mean: {cost_summary['mean']:.3f}")
    print(f"Std:  {cost_summary['std']:.3f}")


if __name__ == "__main__":
    main()
