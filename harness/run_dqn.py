
"""Train and evaluate DQN using the shared experiment harness."""
import pandas as pd
import copy
import torch
from pathlib import Path

from dataclasses import replace

from agents.dqn import DQNAgent
from energy_env.constants import DISCRETE, TRAIN, SHARED_PATH, ALGORITHM_PATH

from .config import load_configs
from .runner import run_experiment
from .splits import load_splits
from .plotting import plot_training_loss, plot_training_rewards, plot_validation_cost
from .evaluate import evaluate


def train_dqn(train_env, val_env, seed, total_timesteps, config, run_dir):
    """Train DQN and return a greedy evaluation policy."""

    run_dir.mkdir(parents=True, exist_ok=True)

    agent = DQNAgent(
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

                torch.save(best_state, run_dir / f"dqn_best_seed_{seed}.pt")

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "step": loss_steps,
        "loss": loss_values,
    }).to_csv(run_dir / f"dqn_loss_seed_{seed}.csv", index=False,)
    
    pd.DataFrame({
        "step": episode_steps,
        "episode_reward": episode_rewards,
    }).to_csv(run_dir / f"dqn_rewards_seed_{seed}.csv", index=False)

    pd.DataFrame({
        "step": validation_steps,
        "val_cost": validation_costs,
    }).to_csv(run_dir / f"dqn_validation_seed_{seed}.csv", index=False,)

    plot_training_loss(loss_steps, loss_values, plots_dir / f"dqn_loss_seed_{seed}.png",)
    plot_training_rewards(episode_steps, episode_rewards, plots_dir / f"dqn_rewards_seed_{seed}.png")
    plot_validation_cost(validation_steps, validation_costs, plots_dir / f"dqn_validation_seed_{seed}.png")


    if best_state is not None:
        agent.q_network.load_state_dict(best_state)
        print(
            f"Seed {seed} | Best validation cost: "
            f"${best_val_cost:.3f} at step {best_step}"
        )

    return agent.policy


def main():
    proto, configs = load_configs(
        SHARED_PATH,
        Path(ALGORITHM_PATH) / "dqn_tuf.json"
    )

    config = configs["dqn"]

    proto = replace(
        proto,
        action_mode=DISCRETE,
        seeds=tuple(config["seeds"]),
        total_timesteps=config["total_timesteps"],
    )

    splits = load_splits(proto.data_path, proto.data_config(),)

    def train_fn(train_env, val_env, seed, total_timesteps, run_dir):
        return train_dqn(
            train_env,
            val_env,
            seed,
            total_timesteps,
            config,
            run_dir,
        )

    results = run_experiment(
        algo="dqn",
        train_fn=train_fn,
        protocol=proto,
        params=config,
        splits=splits,
    )

    print(results.round(3).to_string(index=False))

    print("\nValidation cost across seeds:")
    print(f"Mean: ${results['cost'].mean():.3f}")
    print(f"Std:  ${results['cost'].std():.3f}")


if __name__ == "__main__":
    main()
