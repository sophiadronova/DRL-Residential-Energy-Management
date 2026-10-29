import numpy as np
import pandas as pd

from energy_env.constants import ACTION_IDLE

def evaluate_agent(env, agent=None, num_episodes=10, seed=42):
    """
    Evaluate an agent over multiple episodes.

    If agent is None, use an always-idle battery baseline.

    Returns a dictionary of average performance metrics.
    """
    episode_results = []

    for episode in range(num_episodes):
        obs, info = env.reset(seed=seed + episode)

        total_reward = 0.0
        total_cost = 0.0
        total_grid_import = 0.0
        total_grid_export = 0.0
        steps = 0

        terminated = False
        truncated = False

        while not (terminated or truncated):
            state = env.raw_state()

            if agent is None:
                # Idle action depends on action-space type
                if hasattr(env.action_space, "n"):
                    action = ACTION_IDLE
                else:
                    action = np.array([0.0], dtype=np.float32)
            else:
                action = agent.predict(
                    load=state["load_kw"],
                    renewable=state["renewable_kw"],
                    price=state["price"],
                    soc=state["soc"],
                )

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            total_cost += info["cost"]
            total_grid_import += info["grid_import_kwh"]
            total_grid_export += info.get("grid_export_kwh", 0.0)
            steps += 1

        episode_results.append({
            "episode": episode + 1,
            "reward": total_reward,
            "cost": total_cost,
            "grid_import_kwh": total_grid_import,
            "grid_export_kwh": total_grid_export,
            "steps": steps,
        })

    return pd.DataFrame(episode_results)


def summarize_results(results):
    """Calculate mean and standard deviation across episodes."""
    return results[
        ["reward", "cost", "grid_import_kwh", "grid_export_kwh"]
    ].agg(["mean", "std"])


def compare_agents(env_factory, agents, num_episodes=10, seed=42):
    """
    Evaluate multiple agents on the same episodes.

    env_factory: function that creates a new environment
    agents: dictionary mapping agent names to agent objects
    """
    all_results = []

    for name, agent in agents.items():
        env = env_factory()

        results = evaluate_agent(
            env,
            agent=agent,
            num_episodes=num_episodes,
            seed=seed,
        )

        results["agent"] = name
        all_results.append(results)

        env.close()

    return pd.concat(all_results, ignore_index=True)


def print_comparison(results):
    """Print average metrics for each agent."""
    summary = (
        results.groupby("agent")[
            ["reward", "cost", "grid_import_kwh", "grid_export_kwh"]
        ]
        .mean()
        .round(3)
    )

    print("\nEvaluation Results")
    print(summary.to_string())

    return summary
