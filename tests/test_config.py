
import json
from dataclasses import replace

import pytest

from energy_env.config import BatteryConfig, EnvConfig
from energy_env.constants import (
    SOLAR, WIND, RENEWABLE, LOAD_FORECAST,
    PRICE_DAY_AHEAD, CONTINUOUS, DISCRETE,
)
from harness.config import load_configs
from harness.runner import Protocol


SHARED_PATH = "configs/shared.json"
BASELINES_PATH = "configs/algorithms/baselines.json"


# ============================================================
# Environment configuration tests (existing)
# ============================================================

def test_default_config():
    cfg = EnvConfig()

    assert cfg.battery.capacity_kwh == 5.0
    assert cfg.action_mode == DISCRETE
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


# ============================================================
# Harness configuration tests (new)
# ============================================================

@pytest.fixture
def configs():
    return load_configs(SHARED_PATH, BASELINES_PATH)


def test_load_configs(configs):
    """Verify shared and algorithm configs load into correct types."""
    proto, baselines = configs

    assert isinstance(proto, Protocol)
    assert isinstance(proto.battery, BatteryConfig)
    assert isinstance(baselines, dict)

    assert isinstance(proto.seeds, tuple)
    assert isinstance(proto.eval_splits, tuple)
    assert isinstance(proto.renewable_sources, tuple)
    assert isinstance(proto.optional_obs, tuple)


def test_shared_config_values(configs):
    """Verify Protocol values match shared.json."""
    proto, _ = configs

    with open(SHARED_PATH) as f:
        shared = json.load(f)

    assert proto.data_path == shared["data_path"]
    assert proto.results_dir == shared["results_dir"]
    assert proto.train_episode_len == shared["train_episode_len"]
    assert proto.eval_splits == tuple(shared["eval_splits"])
    assert proto.renewable_sources == tuple(shared["renewable_sources"])
    assert proto.optional_obs == tuple(shared["optional_obs"])
    assert proto.env_kwargs == shared["env_kwargs"]

    for key, value in shared["battery"].items():
        assert getattr(proto.battery, key) == pytest.approx(value)


def test_baseline_config_values(configs):
    """Verify baseline-specific settings are loaded."""
    _, baselines = configs

    with open(BASELINES_PATH) as f:
        expected = json.load(f)

    assert baselines == expected

    for name in (
        "idle",
        "random",
        "rule_based_discrete",
        "rule_based_continuous",
    ):
        assert name in baselines
        assert isinstance(baselines[name]["seeds"], list)
        assert len(baselines[name]["seeds"]) > 0


def test_protocol_preserves_settings(configs):
    """Verify algorithm overrides preserve shared configuration."""
    proto, baselines = configs

    discrete = replace(
        proto,
        action_mode=DISCRETE,
        seeds=tuple(baselines["rule_based_discrete"]["seeds"]),
    )

    continuous = replace(
        proto,
        action_mode=CONTINUOUS,
        seeds=tuple(baselines["rule_based_continuous"]["seeds"]),
    )

    for configured in (discrete, continuous):
        assert configured.battery == proto.battery
        assert configured.renewable_sources == proto.renewable_sources
        assert configured.optional_obs == proto.optional_obs
        assert configured.env_kwargs == proto.env_kwargs
        assert configured.data_path == proto.data_path
        assert configured.results_dir == proto.results_dir

    assert discrete.action_mode == DISCRETE
    assert continuous.action_mode == CONTINUOUS


def test_partial_config_defaults(tmp_path):
    """Verify unspecified shared settings use Protocol defaults."""
    shared_path = tmp_path / "shared.json"
    algorithm_path = tmp_path / "baselines.json"

    shared_path.write_text(
        json.dumps({
            "battery": {"capacity_kwh": 10.0},
            "renewable_sources": [SOLAR, WIND],
        })
    )

    algorithm_path.write_text(
        json.dumps({"idle": {"seeds": [0]}})
    )

    proto, baselines = load_configs(shared_path, algorithm_path)

    assert proto.battery.capacity_kwh == 10.0
    assert proto.battery.max_power_kw == BatteryConfig().max_power_kw
    assert proto.renewable_sources == (SOLAR, WIND)
    assert proto.train_episode_len == Protocol().train_episode_len
    assert baselines["idle"]["seeds"] == [0]


def test_invalid_protocol_field(tmp_path):
    """Verify unknown shared configuration fields are rejected."""
    shared_path = tmp_path / "shared.json"
    algorithm_path = tmp_path / "baselines.json"

    shared_path.write_text(
        json.dumps({"unknown_setting": 123})
    )
    algorithm_path.write_text("{}")

    with pytest.raises(TypeError):
        load_configs(shared_path, algorithm_path)


def test_invalid_battery_field(tmp_path):
    """Verify unknown battery configuration fields are rejected."""
    shared_path = tmp_path / "shared.json"
    algorithm_path = tmp_path / "baselines.json"

    shared_path.write_text(
        json.dumps({
            "battery": {"invalid_battery_setting": 123}
        })
    )
    algorithm_path.write_text("{}")

    with pytest.raises(TypeError):
        load_configs(shared_path, algorithm_path)
