
"""Train and evaluate DQN using the shared experiment harness."""
import pandas as pd
import copy
import torch
from pathlib import Path

from dataclasses import replace

from agents.dqn import DQNAgent
from energy_env.constants import DISCRETE, TRAIN, SHARED_PATH, DQN_PATH, DQN

from .checkpoints import checkpoint_path, save_checkpoint
from .config import load_configs
from .runner import run_experiment
from .splits import load_splits
from .plotting import plot_training_loss, plot_training_rewards, plot_validation_cost
from .evaluate import evaluate


def train_dqn(train_env, val_env, seed, total_timesteps, config,
              run_dir, agent_class=DQNAgent, algo=DQN):
    """Train DQN and return a greedy evaluation policy."""

    run_dir.mkdir(parents=True, exist_ok=True)

    seed_dir = run_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    agent = agent_class(
        obs_dim=train_env.observation_space.shape[0],
        act_dim=train_env.action_space.n,
        config=config,
    )

    obs, _ = train_env.reset(seed=seed)

    episode_reward = 0.0
    episode_count = 0
    losses = []

    loss_steps = []
    loss_values = []

    episode_steps = []
    episode_rewards = []

    eval_frequency = 20000
    validation_steps = []
    validation_costs = []

    best_val_cost = float("inf")
    best_step = 0
    best_state = None

    for step in range(1, total_timesteps + 1):
        epsilon = agent.get_epsilon(step - 1)
        action = agent.select_action(obs, epsilon=epsilon)

        next_obs, reward, terminated, truncated, info = train_env.step(action)
        done = terminated or truncated
        agent.memorize(obs,action, reward, next_obs, terminated,)

        loss = agent.train_step(step)

        if loss is not None:
            losses.append(loss)
            loss_steps.append(step)
            loss_values.append(loss)

        episode_reward += reward

        if done:
            episode_count += 1

            episode_steps.append(step)
            episode_rewards.append(episode_reward)

            if episode_count % 100 == 0:
                mean_loss = sum(losses) / len(losses) if losses else 0.0
                print(
                    f"Seed {seed} | Step {step}/{total_timesteps} | "
                    f"Episode {episode_count} | "
                    f"Reward {episode_reward:.3f} | "
                    f"Loss {mean_loss:.5f} | "
                    f"Epsilon {epsilon:.3f}"
                )
                losses.clear()

            obs, _ = train_env.reset()
            episode_reward = 0.0
        else:
            obs = next_obs

        if step % eval_frequency == 0:
            # Evaluate the current greedy policy on val_env
            result = evaluate(val_env, agent.policy, seed=seed)

            val_cost = result.summary["cost"]

            validation_steps.append(step)
            validation_costs.append(val_cost)

            if val_cost < best_val_cost:
                best_val_cost = val_cost
                best_step = step
                best_state = copy.deepcopy(agent.q_network.state_dict())

                checkpoint = {
                    "algo": str(algo),
                    "seed": int(seed),
                    "obs_dim": int(train_env.observation_space.shape[0]),
                    "act_dim": int(train_env.action_space.n),
                    "config": config.copy(),
                    "best_val_cost": float(best_val_cost),
                    "best_step": int(best_step),
                    "state_dict": best_state,
                }

                save_checkpoint(checkpoint, checkpoint_path(run_dir, algo, seed))
                
            print(
                f"Seed {seed} | Step {step}/{total_timesteps} | "
                f"Val cost {val_cost:.3f} | "
                f"Best {best_val_cost:.3f}"
            )

    pd.DataFrame({
        "step": loss_steps,
        "loss": loss_values,
    }).to_csv(seed_dir / f"loss.csv", index=False,)
    
    pd.DataFrame({
        "step": episode_steps,
        "episode_reward": episode_rewards,
    }).to_csv(seed_dir / f"rewards.csv", index=False)

    pd.DataFrame({
        "step": validation_steps,
        "val_cost": validation_costs,
    }).to_csv(seed_dir / f"validation.csv", index=False,)

    plot_training_loss(loss_steps, loss_values, seed_dir / "loss.png", algo=algo)
    plot_training_rewards(episode_steps, episode_rewards, seed_dir / "rewards.png", algo=algo)
    plot_validation_cost(validation_steps, validation_costs, seed_dir / "validation.png", algo=algo)


    if best_state is not None:
        agent.q_network.load_state_dict(best_state)
        print(
            f"Seed {seed} | Best validation cost: "
            f"{best_val_cost:.3f} at step {best_step}"
        )

    return agent.policy

def save_aggregate_summary(results, run_dir, split="val"):
    """Save mean and std of evaluation metrics across seeds."""

    if "split" in results.columns:
        results = results[results["split"] == split]

    numeric = results.select_dtypes(include="number")
    numeric = numeric.drop(columns=["seed"], errors="ignore")

    summary = (
        numeric.agg(["mean", "std"])
        .T
        .rename_axis("metric")
        .reset_index()
    )

    summary.to_csv(
        run_dir / f"{split}_summary.csv",
        index=False,
    )

    return summary

def save_learning_curves(run_dir, seeds, name=DQN):
    """Save combined DQN learning curves"""

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    run_dir = Path(run_dir)
    frames = {}

    for seed in seeds:
        seed_dir = run_dir / f"seed_{seed}"
        rewards = pd.read_csv(seed_dir / "rewards.csv")
        validation = pd.read_csv(seed_dir / "validation.csv")

        # convert negative episode reward to training cost.
        # and average cost over previous 50 training episodes to reduce noise
        rewards["train_episode_cost"] = (
            -rewards["episode_reward"]
        ).rolling(window=50, min_periods=1).mean()

        # combine training costs and validation costs by step.
        frame = pd.merge(
            rewards[["step", "train_episode_cost"]],
            validation[["step", "val_cost"]],
            on="step",
            how="outer",
        ).sort_values("step")

        frames[seed] = frame

    ink, muted, grid, line = "#1f2937", "#6b7280", "#e5e7eb", "#2563eb"
    panels = (("val_cost", "Validation cost (full year, GBP)"),
              ("train_episode_cost", "Training cost per episode (one week, GBP)"))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), dpi=150)

    for ax, (column, title) in zip(axes, panels):
        for frame in frames.values():
            data = frame.dropna(subset=[column])
            ax.plot(data["step"], data[column], color=line, alpha=0.28, linewidth=1)

        combined = pd.concat(frames.values()).dropna(subset=[column])
        mean = combined.groupby("step")[column].mean()

        ax.plot(mean.index, mean.values, color=line, linewidth=1.8)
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

def main():
    proto, configs = load_configs(
        SHARED_PATH,
        DQN_PATH
    )

    config = configs[DQN]

    proto = replace(
        proto,
        action_mode=DISCRETE,
        seeds=tuple(config["seeds"]),
        total_timesteps=config["total_timesteps"],
    )

    splits = load_splits(proto.data_path, proto.data_config(),)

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
        )

    results = run_experiment(
        algo=DQN,
        train_fn=train_fn,
        protocol=proto,
        params=config,
        splits=splits,
    )

    plot_path = save_learning_curves(run_dir_path, proto.seeds,)
    print(f"Learning curves saved to {plot_path.parent}")

    print(results.round(3).to_string(index=False))

    if run_dir_path is None:
        raise RuntimeError("No training run directory was created.")

    summary = save_aggregate_summary(
        results,
        run_dir_path,
        split="val",
    )

    cost_summary = summary.set_index("metric").loc["cost"]

    print("\nValidation cost across seeds:")
    print(f"Mean: {cost_summary['mean']:.3f}")
    print(f"Std:  {cost_summary['std']:.3f}")


if __name__ == "__main__":
    main()
