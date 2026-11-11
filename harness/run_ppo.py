from __future__ import annotations

from dataclasses import replace

import pandas as pd

from agents.ppo import PPOAgent
from energy_env.constants import CONTINUOUS, PPO, PPO_PATH, SHARED_PATH

from .config import load_configs
from .evaluate import evaluate
from .results import aggregate
from .runner import run_experiment
from .splits import load_splits


def train_ppo(train_env, val_env, seed, total_timesteps, config, eval_every_updates=5, log=print):
    """Train one PPO agent and return its best-on-validation deterministic policy."""
    if train_env.cfg.action_mode != CONTINUOUS:
        raise ValueError("PPO uses the continuous action space; set action_mode to 'continuous'")

    agent = PPOAgent(train_env.observation_space.shape[0], train_env.action_space.shape[0], config)
    n_steps = agent.cfg["n_steps"]
    n_updates = max(1, total_timesteps // n_steps)

    obs, _ = train_env.reset(seed=seed)
    best_cost, best_state = float("inf"), agent.state_dict()
    for update in range(1, n_updates + 1):
        agent.set_progress((update - 1) / n_updates)
        obs, episode_costs = agent.collect_rollout(train_env, obs)
        stats = agent.update()

        if update % eval_every_updates == 0 or update == n_updates:
            val_cost = evaluate(val_env, agent.policy, seed=seed, with_baseline=False).summary["cost"]
            if val_cost < best_cost:
                best_cost, best_state = val_cost, agent.state_dict()
            train_cost = sum(episode_costs) / len(episode_costs) if episode_costs else float("nan")
            log(f"[ppo seed {seed}] update {update}/{n_updates} steps {update * n_steps} "
                f"train week cost {train_cost:.3f} | val cost {val_cost:.2f} (best {best_cost:.2f}) | "
                f"entropy {stats['entropy']:.3f} kl {stats['approx_kl']:.4f}")

    agent.load_state_dict(best_state)
    return agent.policy


def main(proto=None, algorithm_config=None):
    if proto is None or algorithm_config is None:
        proto, algorithm_config = load_configs(SHARED_PATH, PPO_PATH)

    settings = dict(algorithm_config[PPO])
    seeds = tuple(settings.pop("seeds", proto.seeds))
    total_timesteps = settings.pop("total_timesteps", proto.total_timesteps)
    eval_every = settings.pop("eval_every_updates", 5)
    proto = replace(proto, action_mode=CONTINUOUS, seeds=seeds, total_timesteps=total_timesteps)

    splits = load_splits(proto.data_path, proto.data_config())

    def train_fn(train_env, val_env, seed, steps):
        return train_ppo(train_env, val_env, seed, steps, settings, eval_every)

    results = run_experiment(PPO, train_fn, proto, params={**settings, "eval_every_updates": eval_every},
                             splits=splits)
    pd.set_option("display.width", 200)
    print(aggregate(results).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
