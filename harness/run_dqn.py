
"""Train and evaluate DQN using the shared experiment harness."""

from dataclasses import replace

from agents.dqn import DQNAgent
from energy_env.constants import DISCRETE, TRAIN, SHARED_PATH

from .config import load_configs
from .runner import run_experiment
from .splits import load_splits
from .plotting import plot_training_loss


def train_dqn(train_env, val_env, seed, total_timesteps, config, run_dir):
    """Train DQN and return a greedy evaluation policy."""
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

    for step in range(1, total_timesteps + 1):
        epsilon = agent.get_epsilon(step - 1)
        action = agent.select_action(obs, epsilon=epsilon)

        next_obs, reward, terminated, truncated, _ = train_env.step(action)
        done = terminated or truncated

        agent.store_transition(
            obs,
            action,
            reward,
            next_obs,
            terminated,
        )

        loss = agent.train_step(step)
        if loss is not None:
            losses.append(loss)
            loss_steps.append(step)
            loss_values.append(loss)

        episode_reward += reward

        if done:
            episode_count += 1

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

    plots_dir = run_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plot_training_loss(loss_steps, loss_values, plots_dir / f"dqn_loss_seed_{seed}.png",)
    return agent.policy


def main():
    proto, configs = load_configs(
        SHARED_PATH,
        "configs/algorithms/dqn.json",
    )

    config = configs["dqn"]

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


if __name__ == "__main__":
    main()
