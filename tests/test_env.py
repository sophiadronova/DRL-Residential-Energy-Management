import numpy as np
import pytest

from energy_env.config import EnvConfig, BatteryConfig
from energy_env.data import EnergyData
from energy_env.env import (
    EnergyManagementEnv,
    ACTION_CHARGE,
    ACTION_IDLE,
    ACTION_DISCHARGE,
)
from energy_env.constants import (
    LOAD, PRICE_CURRENT, SOLAR, WIND,
    DISCRETE, CONTINUOUS,
)


@pytest.fixture
def sample_data():
    """Simple 24-hour dataset with predictable energy values."""
    return EnergyData(
        columns={
            LOAD: np.full(24, 1.0),
            PRICE_CURRENT: np.full(24, 0.2),
            SOLAR: np.full(24, 0.4),
            WIND: np.full(24, 0.2),
        },
        hour=np.arange(24),
        month=np.ones(24),
    )


def make_test_env(sample_data, **kwargs):
    cfg = EnvConfig(
        episode_len=24,
        random_start=False,
        **kwargs,
    )
    return EnergyManagementEnv(sample_data, cfg)


def test_environment_reset(sample_data):
    env = make_test_env(sample_data)

    obs, info = env.reset(seed=42)

    assert env.observation_space.contains(obs)
    assert obs.shape == (len(env.cfg.obs_names),)
    assert env.soc == pytest.approx(0.5)
    assert info["start_index"] == 0


def test_battery_soc_limits(sample_data):
    env = make_test_env(sample_data)

    env.reset(seed=42)

    # Charge until the battery reaches maximum SoC
    for _ in range(20):
        env.step(ACTION_CHARGE)
        assert env.cfg.battery.soc_min - 1e-6 <= env.soc <= env.cfg.battery.soc_max + 1e-6

    assert env.soc == pytest.approx(env.cfg.battery.soc_max)

    # Reset and discharge until minimum SoC
    env.reset(seed=42)

    for _ in range(20):
        env.step(ACTION_DISCHARGE)
        assert env.cfg.battery.soc_min - 1e-6 <= env.soc <= env.cfg.battery.soc_max + 1e-6

    assert env.soc == pytest.approx(env.cfg.battery.soc_min)


def test_energy_balance(sample_data):
    cfg = EnvConfig(
        renewable_sources=(SOLAR, WIND),
        episode_len=24,
        random_start=False,
    )
    env = EnergyManagementEnv(sample_data, cfg)
    env.reset()

    for action in (ACTION_CHARGE, ACTION_IDLE, ACTION_DISCHARGE):
        _, _, _, _, info = env.step(action)

        dt = cfg.dt_hours
        renewable = info["renewable_kw"] * dt
        load = info["load_kw"] * dt
        battery = info["battery_kw"] * dt

        # Energy entering the household bus
        incoming = (
            renewable
            + info["grid_import_kwh"]
            + max(-battery, 0.0)
        )

        # Energy leaving the household bus
        outgoing = (
            load
            + max(battery, 0.0)
            + info["grid_export_kwh"]
            + info["curtailed_kwh"]
        )

        assert incoming == pytest.approx(outgoing)


def test_reward_calculation(sample_data):
    env = make_test_env(sample_data)
    env.reset()

    _, reward, _, _, info = env.step(ACTION_IDLE)

    # Load = 1.0 kW, solar = 0.4 kW
    # Net import = 0.6 kWh, price = 0.2
    expected_cost = (1.0 - 0.4) * 0.2

    assert info["cost"] == pytest.approx(expected_cost)
    assert reward == pytest.approx(-expected_cost)


def test_continuous_actions(sample_data):
    env = make_test_env(
        sample_data,
        action_mode=CONTINUOUS,
    )

    env.reset()

    initial_soc = env.soc

    env.step(np.array([1.0], dtype=np.float32))
    assert env.soc > initial_soc

    charged_soc = env.soc

    env.step(np.array([-1.0], dtype=np.float32))
    assert env.soc < charged_soc


def test_episode_truncation(sample_data):
    env = make_test_env(sample_data)

    env.reset()

    for step in range(24):
        _, _, terminated, truncated, info = env.step(ACTION_IDLE)

        assert not terminated
        assert truncated == (step == 23)

    assert "episode" in info
    assert info["episode"]["final_soc"] == pytest.approx(env.soc)

    # Cannot step again after episode finishes
    with pytest.raises(RuntimeError):
        env.step(ACTION_IDLE)

def test_combined_renewables(sample_data):
    env = make_test_env(
        sample_data,
        renewable_sources=(SOLAR, WIND),
    )
    env.reset()

    obs, reward, _, _, info = env.step(ACTION_IDLE)

    # Load = 1.0 kW
    # Solar = 0.4 kW, wind = 0.2 kW
    # Net grid import = 0.4 kWh

    assert info["renewable_kw"] == pytest.approx(0.6)
    assert info["grid_import_kwh"] == pytest.approx(0.4)
    assert info["cost"] == pytest.approx(0.08)
    assert reward == pytest.approx(-0.08)

def test_grid_export():
    data = EnergyData(
        columns={
            LOAD: np.full(24, 0.5),
            PRICE_CURRENT: np.full(24, 0.2),
            SOLAR: np.full(24, 1.0),
            WIND: np.full(24, 0.5),
        },
        hour=np.arange(24),
        month=np.ones(24),
    )

    cfg = EnvConfig(
        renewable_sources=(SOLAR, WIND),
        allow_export=True,
        export_price_ratio=0.5,
        episode_len=24,
        random_start=False,
    )

    env = EnergyManagementEnv(data, cfg)
    env.reset()

    _, reward, _, _, info = env.step(ACTION_IDLE)

    # Renewable = 1.5 kW, load = 0.5 kW
    # Export = 1.0 kWh
    # Export revenue = 1.0 * 0.2 * 0.5 = 0.10

    assert info["grid_import_kwh"] == pytest.approx(0.0)
    assert info["grid_export_kwh"] == pytest.approx(1.0)
    assert info["cost"] == pytest.approx(-0.10)
    assert reward == pytest.approx(0.10)

def test_renewable_curtailment():
    data = EnergyData(
        columns={
            LOAD: np.full(24, 0.5),
            PRICE_CURRENT: np.full(24, 0.2),
            SOLAR: np.full(24, 1.0),
            WIND: np.full(24, 0.5),
        },
        hour=np.arange(24),
        month=np.ones(24),
    )

    cfg = EnvConfig(
        renewable_sources=(SOLAR, WIND),
        allow_export=False,
        episode_len=24,
        random_start=False,
    )

    env = EnergyManagementEnv(data, cfg)
    env.reset()

    _, reward, _, _, info = env.step(ACTION_IDLE)

    # Renewable = 1.5 kW, load = 0.5 kW
    # Surplus = 1.0 kWh, which must be curtailed

    assert info["grid_export_kwh"] == pytest.approx(0.0)
    assert info["curtailed_kwh"] == pytest.approx(1.0)
    assert info["grid_import_kwh"] == pytest.approx(0.0)
    assert reward == pytest.approx(0.0)

@pytest.mark.parametrize("coefficient", [0.0, 0.005, 0.01, 0.02])
@pytest.mark.parametrize("action", [-1.0, 0.0, 1.0])
def test_degradation_calculation(sample_data, coefficient, action):
    battery = BatteryConfig(
        degradation_cost_per_kwh=coefficient,
    )

    env = make_test_env(
        sample_data,
        battery=battery,
        action_mode=CONTINUOUS,
    )
    env.reset(seed=0)

    _, reward, _, _, info = env.step(
        np.array([action], dtype=np.float32)
    )

    expected = (
        coefficient
        * abs(info["battery_kw"])
        * env.cfg.dt_hours
    )

    assert info["degradation_cost"] == pytest.approx(expected)
    assert info["total_cost"] == pytest.approx(
        info["cost"] + expected
    )
    assert reward == pytest.approx(
        -info["total_cost"] * env.cfg.reward_scale
    )

def test_no_degradation_when_idle(sample_data):
    battery = BatteryConfig(
        degradation_cost_per_kwh=0.01,
    )

    env = make_test_env(
        sample_data,
        battery=battery,
        action_mode=CONTINUOUS,
    )
    env.reset(seed=0)

    _, _, _, _, info = env.step(
        np.array([0.0], dtype=np.float32)
    )

    assert info["battery_kw"] == pytest.approx(0.0)
    assert info["degradation_cost"] == pytest.approx(0.0)

def test_degradation_episode_summary(sample_data):
    battery = BatteryConfig(
        degradation_cost_per_kwh=0.01,
    )

    env = make_test_env(
        sample_data,
        battery=battery,
        action_mode=CONTINUOUS,
    )
    env.reset(seed=0)

    total_degradation = 0.0
    total_electricity = 0.0

    for _ in range(24):
        _, _, _, truncated, info = env.step(
            np.array([-1.0], dtype=np.float32)
        )

        total_degradation += info["degradation_cost"]
        total_electricity += info["cost"]

    assert truncated

    episode = info["episode"]

    assert episode["degradation_cost"] == pytest.approx(
        total_degradation
    )
    assert episode["cost"] == pytest.approx(
        total_electricity
    )
    assert episode["total_cost"] == pytest.approx(
        total_electricity + total_degradation
    )

def test_negative_degradation_coefficient():
    with pytest.raises(ValueError):
        BatteryConfig(degradation_cost_per_kwh=-0.01)

def test_degradation_config(sample_data):
    coefficient = 0.01

    battery = BatteryConfig(
        degradation_cost_per_kwh=coefficient,
    )

    train_env = make_test_env(
        sample_data,
        battery=battery,
        action_mode=CONTINUOUS,
    )

    val_env = make_test_env(
        sample_data,
        battery=battery,
        action_mode=CONTINUOUS,
    )

    assert train_env.cfg.battery.degradation_cost_per_kwh == pytest.approx(coefficient)
    assert val_env.cfg.battery.degradation_cost_per_kwh == pytest.approx(coefficient)