
"""Train and evaluate SAC using the shared experiment harness."""
import pandas as pd
import copy
import torch
from pathlib import Path

from dataclasses import replace

from agents.sac import SACAgent
from energy_env.constants import CONTINUOUS, SHARED_PATH, SAC_PATH, SAC

from .checkpoints import checkpoint_path, save_checkpoint
from .config import load_configs
from .runner import run_experiment
from .splits import load_splits
from .plotting import plot_sac_losses, plot_training_rewards, plot_validation_cost
from .evaluate import evaluate
from .run_dqn import save_aggregate_summary, save_learning_curves


def train_sac(train_env, val_env, seed, total_timesteps, config, run_dir):
    """Train SAC and return a deterministic evaluation policy."""

    run_dir.mkdir(parents=True, exist_ok=True)

    seed_dir = run_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    agent = SACAgent(
        obs_dim=train_env.observation_space.shape[0],
        act_dim=train_env.action_space.shape[0],
        config=config,
    )

    obs, _ = train_env.reset(seed=seed)
    train_env.action_space.seed(seed)

    episode_reward = 0.0
    episode_count = 0

    loss_steps = []
    q1_losses = []
    q2_losses = []
    actor_losses = []
    alpha_losses = []
    alphas = []

    episode_steps = []
    episode_rewards = []

    eval_frequency = config.get("eval_frequency", 20000)
    validation_steps = []
    validation_costs = []

    best_val_cost = float("inf")
    best_step = 0
    best_state = None

    for step in range(1, total_timesteps + 1):
        if step <= agent.learning_starts:
            action = train_env.action_space.sample()
        else:
            action = agent.select_action(obs)

        next_obs, reward, terminated, truncated, info = train_env.step(action)
        done = terminated or truncated

        agent.memorize(obs, action, reward, next_obs, terminated)

        stats = agent.train_step(step)

        if stats is not None:
            loss_steps.append(step)
            q1_losses.append(stats["q1_loss"])
            q2_losses.append(stats["q2_loss"])
            actor_losses.append(stats["actor_loss"])
            alpha_losses.append(stats["alpha_loss"])
            alphas.append(stats["alpha"])

        episode_reward += reward

        if done:
            episode_count += 1

            episode_steps.append(step)
            episode_rewards.append(episode_reward)

            if episode_count % 100 == 0:
                print(
                    f"Seed {seed} | Step {step}/{total_timesteps} | "
                    f"Episode {episode_count} | "
                    f"Reward {episode_reward:.3f} | "
                    f"Alpha {agent.alpha.item():.4f}"
                )

            obs, _ = train_env.reset()
            episode_reward = 0.0
        else:
            obs = next_obs

        if step % eval_frequency == 0 or step == total_timesteps:
            # Evaluate the current deterministic policy on val_env
            result = evaluate(val_env, agent.policy, seed=seed)

            val_cost = float(result.summary["cost"])

            validation_steps.append(step)
            validation_costs.append(val_cost)

            if val_cost < best_val_cost:
                best_val_cost = val_cost
                best_step = step
                best_state = copy.deepcopy(agent.state_dict())

                checkpoint = {
                    "algo": str(SAC),
                    "seed": int(seed),
                    "obs_dim": int(train_env.observation_space.shape[0]),
                    "act_dim": int(train_env.action_space.shape[0]),
                    "config": config.copy(),
                    "best_val_cost": float(best_val_cost),
                    "best_step": int(best_step),
                    "state_dict": best_state,
                }

                save_checkpoint(checkpoint, checkpoint_path(run_dir, SAC, seed))

            print(
                f"Seed {seed} | Step {step}/{total_timesteps} | "
                f"Val cost {val_cost:.3f} | "
                f"Best {best_val_cost:.3f}"
            )

    pd.DataFrame({
        "step": loss_steps,
        "q1_loss": q1_losses,
        "q2_loss": q2_losses,
        "actor_loss": actor_losses,
        "alpha_loss": alpha_losses,
        "alpha": alphas,
    }).to_csv(seed_dir / "loss.csv", index=False)

    pd.DataFrame({
        "step": episode_steps,
        "episode_reward": episode_rewards,
    }).to_csv(seed_dir / "rewards.csv", index=False)

    pd.DataFrame({
        "step": validation_steps,
        "val_cost": validation_costs,
    }).to_csv(seed_dir / "validation.csv", index=False)

    plot_sac_losses(loss_steps, q1_losses, q2_losses, actor_losses, seed_dir / "loss.png")
    plot_training_rewards(episode_steps, episode_rewards, seed_dir / "rewards.png", algo=SAC)
    plot_validation_cost(validation_steps, validation_costs, seed_dir / "validation.png", algo=SAC)

    if best_state is not None:
        agent.load_state_dict(best_state)
        print(
            f"Seed {seed} | Best validation cost: "
            f"{best_val_cost:.3f} at step {best_step}"
        )

    return agent.policy


def load_policy(path):
    """Load a saved SAC policy for evaluation."""

    checkpoint = torch.load(path, weights_only=True)

    agent = SACAgent(
        obs_dim=checkpoint["obs_dim"],
        act_dim=checkpoint["act_dim"],
        config=checkpoint["config"],
    )

    agent.load_state_dict(checkpoint["state_dict"])

    return agent.policy


def main():
    proto, configs = load_configs(
        SHARED_PATH,
        SAC_PATH
    )

    config = configs[SAC]

    proto = replace(
        proto,
        action_mode=CONTINUOUS,
        seeds=tuple(config["seeds"]),
        total_timesteps=config["total_timesteps"],
        env_kwargs={
            **proto.env_kwargs,
            "forecast_horizon": config.get("forecast_horizon", 0),
            "future_load": config.get("future_load", False),
            "future_price": config.get("future_price", False),
        },
    )
    print("Environment settings:", proto.env_kwargs)

    splits = load_splits(proto.data_path, proto.data_config(),)

    run_dir_path = None
    def train_fn(train_env, val_env, seed, total_timesteps, run_dir):
        nonlocal run_dir_path

        if run_dir_path is None:
            run_dir_path = Path(run_dir)
        elif run_dir_path != Path(run_dir):
            raise ValueError("Expected all seeds to share one run directory.")

        return train_sac(
            train_env,
            val_env,
            seed,
            total_timesteps,
            config,
            Path(run_dir),
        )

    results = run_experiment(
        algo=SAC,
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
        name=SAC,
    )
    print(f"Learning curves saved to {plot_path.parent}")

    print(results.round(3).to_string(index=False))

    summary = save_aggregate_summary(
        results,
        run_dir_path,
        split="val",
    )

    cost_summary = summary.set_index("metric").loc["cost"]

    print("\nSAC validation cost across seeds:")
    print(f"Mean: {cost_summary['mean']:.3f}")
    print(f"Std:  {cost_summary['std']:.3f}")


if __name__ == "__main__":
    main()
