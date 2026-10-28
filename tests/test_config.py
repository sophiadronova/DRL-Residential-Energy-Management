import json

import pytest

from energy_env.config import BatteryConfig, EnvConfig, load_config
from energy_env.constants import (
    SOLAR, WIND, RENEWABLE, LOAD_FORECAST,
    PRICE_DAY_AHEAD, CONTINUOUS,
)


def test_default_config():
    cfg = EnvConfig()

    assert cfg.battery.capacity_kwh == 5.0
    assert cfg.action_mode == "discrete"
    assert cfg.renewable_sources == (SOLAR,)
    assert cfg.optional_obs == ()
    assert cfg.episode_len == 168

    assert RENEWABLE in cfg.obs_names
    assert LOAD_FORECAST not in cfg.obs_names


def test_custom_config():
    cfg = EnvConfig(
        renewable_sources=(SOLAR, WIND),
        action_mode=CONTINUOUS,
        optional_obs=(LOAD_FORECAST, PRICE_DAY_AHEAD),
    )

    assert cfg.renewable_sources == (SOLAR, WIND)
    assert cfg.action_mode == CONTINUOUS
    assert RENEWABLE in cfg.obs_names
    assert LOAD_FORECAST in cfg.obs_names
    assert PRICE_DAY_AHEAD in cfg.obs_names

    # No renewable sources should remove renewable observations
    no_renewables = EnvConfig(renewable_sources=())
    assert RENEWABLE not in no_renewables.obs_names


@pytest.mark.parametrize(
    "kwargs",
    [
        {"capacity_kwh": 0},
        {"max_power_kw": -1},
        {"round_trip_efficiency": 1.5},
        {"soc_min": 0.9, "soc_max": 0.1},
        {"initial_soc": 1.0},
    ],
)
def test_invalid_battery_config(kwargs):
    with pytest.raises(ValueError):
        BatteryConfig(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"action_mode": "invalid"},
        {"renewable_sources": ("hydro",)},
        {"optional_obs": ("invalid",)},
        {"episode_len": 0},
        {"dt_hours": 0},
        {"reward_scale": -1},
    ],
)
def test_invalid_env_config(kwargs):
    with pytest.raises(ValueError):
        EnvConfig(**kwargs)


def test_load_config(tmp_path):
    settings = {
        "battery": {
            "capacity_kwh": 10.0,
        },
        "renewable_sources": ["solar", "wind"],
        "action_mode": "continuous",
        "optional_obs": ["load_forecast"],
        "episode_len": 24,
    }

    path = tmp_path / "test_config.json"
    path.write_text(json.dumps(settings))

    cfg = load_config(str(path))

    assert cfg.battery.capacity_kwh == 10.0
    assert cfg.renewable_sources == (SOLAR, WIND)
    assert cfg.optional_obs == (LOAD_FORECAST,)
    assert cfg.action_mode == CONTINUOUS
    assert cfg.episode_len == 24