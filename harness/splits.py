"""Chronological train / validation / test split and environment builders.
    train  2015-2017   
    val    2018
    test   2019
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from energy_env import EnergyData, EnergyManagementEnv, EnvConfig, make_env
from energy_env.data import split_data
from energy_env.constants import DEFAULT_DATA_PATH, DATA_SPLITS, TRAIN, VAL, TEST, DISCRETE, OPTIONAL_OBS, RENEWABLE_SOURCES 


@dataclass
class Splits:
    train: EnergyData
    val: EnergyData
    test: EnergyData
    scales: dict[str, float]  # observation scales, fitted on the training years only
    config: EnvConfig  # decides which columns were loaded (renewable_sources, optional_obs)

    def __getitem__(self, name: str) -> EnergyData:
        if name not in DATA_SPLITS:
            raise KeyError(f"unknown split {name!r}; use 'train', 'val' or 'test'")
        return getattr(self, name)


def splits_from_frame(df: pd.DataFrame, config: EnvConfig | None = None) -> Splits:
    """Cut the household DataFrame into train/val/test and load each part with config."""
    config = config or EnvConfig()
    train_df, val_df, test_df = split_data(df)
    train, val, test = (EnergyData.from_gb_household(part, config) for part in (train_df, val_df, test_df))
    return Splits(train, val, test, train.scales(config), config)


def load_splits(path: str = DEFAULT_DATA_PATH, config: EnvConfig | None = None) -> Splits:
    """Load the cleaned household CSV and split it. `config` only picks the columns / scales to
    build (e.g. EnvConfig(renewable_sources=("solar", "wind"), optional_obs=("load_forecast",)))."""
    return splits_from_frame(pd.read_csv(path), config)


def make_envs(splits: Splits, action_mode: str = DISCRETE, train_episode_len: int = 168,
              **config_kwargs) -> dict[str, EnergyManagementEnv]:
    """Build the three environments.

    train: short random-start episodes (default one week) so the agent sees every season.
    val/test: One episode covering the whole split, always starting at its first hour, so every
              algorithm is judged on exactly the same year.
    """
    for name in (RENEWABLE_SOURCES, OPTIONAL_OBS):
        if name in config_kwargs and tuple(config_kwargs[name]) != getattr(splits.config, name):
            raise ValueError(f"{name} must match the config the splits were loaded with "
                             f"({getattr(splits.config, name)}); call load_splits with that config")
        config_kwargs.pop(name, None)
    common = dict(action_mode=action_mode, renewable_sources=splits.config.renewable_sources,
                  optional_obs=splits.config.optional_obs, **config_kwargs)
    return {
        TRAIN: make_env(splits.train, scales=splits.scales, episode_len=train_episode_len,
                          random_start=True, **common),
        VAL: make_env(splits.val, scales=splits.scales, episode_len=None, random_start=False, **common),
        TEST: make_env(splits.test, scales=splits.scales, episode_len=None, random_start=False, **common),
    }
