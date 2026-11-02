from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from energy_env import BatteryConfig, EnvConfig
from energy_env.constants import SOLAR, DISCRETE, TRAIN, VAL, BATTERY, DEFAULT_DATA_PATH

from .evaluate import evaluate
from .results import load_summaries, save_result
from .splits import Splits, load_splits, make_envs


@dataclass
class Protocol:
    """The settings every algorithm shares"""
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)
    total_timesteps: int = 100_000  # environment steps each algorithm may use for training
    eval_splits: tuple[str, ...] = (VAL, )
    action_mode: str = DISCRETE  # "discrete" for (Double) DQN, "continuous" for PPO / SAC
    train_episode_len: int = 168
    battery: BatteryConfig | None = None  # None = default 5 kWh / 2.5 kW
    renewable_sources: tuple[str, ...] = (SOLAR,)  # e.g. (SOLAR, WIND); decides the columns loaded
    optional_obs: tuple[str, ...] = ()  # e.g. (LOAD_FORECAST,)
    data_path: str = DEFAULT_DATA_PATH
    results_dir: str = "results"
    env_kwargs: dict = field(default_factory=dict)  # other EnvConfig fields, e.g. allow_export=True

    def data_config(self) -> EnvConfig:
        """Decides which columns are loaded and scaled."""
        return EnvConfig(renewable_sources=self.renewable_sources, optional_obs=self.optional_obs)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def run_experiment(algo: str, train_fn, protocol: Protocol | None = None, params: dict | None = None,
                   splits: Splits | None = None) -> pd.DataFrame:
    """Train + evaluate algorithm once per seed. Saves every run and returns its summaries."""
    proto = protocol or Protocol()
    splits = splits or load_splits(proto.data_path, proto.data_config())
    env_kwargs = dict(proto.env_kwargs)
    if proto.battery is not None:
        env_kwargs[BATTERY] = proto.battery
    for seed in proto.seeds:
        set_seed(seed)
        envs = make_envs(splits, action_mode=proto.action_mode,
                         train_episode_len=proto.train_episode_len, **env_kwargs)
        policy = train_fn(envs[TRAIN], envs[VAL], seed, proto.total_timesteps)
        run_params = {"total_timesteps": proto.total_timesteps, "action_mode": proto.action_mode,
                      **(params or {})}
        for split in proto.eval_splits:
            result = evaluate(envs[split], policy, seed=seed)
            save_result(result, algo, split, seed, run_params, proto.results_dir)
    df = load_summaries(proto.results_dir)
    return df[df["algo"] == algo].reset_index(drop=True)


def run_baseline(name: str, policy_factory, protocol: Protocol | None = None, params: dict | None = None,
                 splits: Splits | None = None) -> pd.DataFrame:
    return run_experiment(name, lambda tr, va, seed, steps: policy_factory(seed), protocol, params, splits)
