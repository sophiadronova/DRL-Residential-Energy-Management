"""Tests for future load and electricity price observations."""

import numpy as np
import pytest

from energy_env.config import EnvConfig
from energy_env.env import EnergyManagementEnv
from energy_env.constants import CONTINUOUS, LOAD, PRICE_CURRENT, SOLAR


class MockEnergyData:
    """Small synthetic dataset with known hourly values."""

    def __init__(self, n=200):
        self.columns = {
            LOAD: np.arange(n, dtype=float) + 1.0,
            PRICE_CURRENT: np.arange(n, dtype=float) * 0.01 + 0.05,
            SOLAR: np.zeros(n, dtype=float),
        }
        self.hour = np.arange(n) % 24
        self.month = np.ones(n, dtype=int)

    def __len__(self):
        return len(self.hour)

    def scales(self, config):
        return {
            LOAD: 10.0,
            PRICE_CURRENT: 0.5,
            SOLAR: 1.0,
        }


def make_test_env(
    n=200,
    horizon=6,
    future_load=False,
    future_price=False,
    normalize=False,
    episode_len=168,
    random_start=False,
):
    """Create a synthetic environment for testing future information."""

    data = MockEnergyData(n)

    config = EnvConfig(
        action_mode=CONTINUOUS,
        forecast_horizon=horizon,
        future_load=future_load,
        future_price=future_price,
        normalize_obs=normalize,
        episode_len=episode_len,
        random_start=random_start,
    )

    return EnergyManagementEnv(data, config)


@pytest.mark.parametrize(
    "future_load,future_price,expected_dim",
    [
        (False, False, 8),
        (True, False, 14),
        (False, True, 14),
        (True, True, 20),
    ],
)
def test_observation_dimensions(
    future_load, future_price, expected_dim
):
    """Observation dimensions should match the selected configuration."""

    env = make_test_env(
        future_load=future_load,
        future_price=future_price,
    )

    obs, _ = env.reset(seed=0)

    assert obs.shape == (expected_dim,)
    assert env.observation_space.shape == (expected_dim,)
    assert env.observation_space.contains(obs)


def test_future_load_values():
    """Future load should correspond to hours t+1 through t+6."""

    env = make_test_env(future_load=True)

    obs, _ = env.reset(seed=0)

    for i in range(1, 7):
        index = env.cfg.obs_names.index(f"future_load_{i}")

        expected = env.data.columns[LOAD][i]
        assert obs[index] == pytest.approx(expected)

    # Advance one hour and verify that the forecast shifts.
    next_obs, _, _, _, _ = env.step(np.array([0.0]))

    for i in range(1, 7):
        index = env.cfg.obs_names.index(f"future_load_{i}")

        expected = env.data.columns[LOAD][1 + i]
        assert next_obs[index] == pytest.approx(expected)


def test_future_price_values():
    """Future prices should correspond to hours t+1 through t+6."""

    env = make_test_env(future_price=True)

    obs, _ = env.reset(seed=0)

    for i in range(1, 7):
        index = env.cfg.obs_names.index(f"future_price_{i}")

        expected = env.data.columns[PRICE_CURRENT][i]
        assert obs[index] == pytest.approx(expected)

    next_obs, _, _, _, _ = env.step(np.array([0.0]))

    for i in range(1, 7):
        index = env.cfg.obs_names.index(f"future_price_{i}")

        expected = env.data.columns[PRICE_CURRENT][1 + i]
        assert next_obs[index] == pytest.approx(expected)


def test_both_future_features():
    """Both future load and price should appear in the observation."""

    env = make_test_env(
        future_load=True,
        future_price=True,
    )

    obs, _ = env.reset(seed=0)

    for i in range(1, 7):
        load_index = env.cfg.obs_names.index(f"future_load_{i}")
        price_index = env.cfg.obs_names.index(f"future_price_{i}")

        assert obs[load_index] == pytest.approx(
            env.data.columns[LOAD][i]
        )
        assert obs[price_index] == pytest.approx(
            env.data.columns[PRICE_CURRENT][i]
        )


def test_future_normalization():
    """Future features should use the same scales as current features."""

    env = make_test_env(
        future_load=True,
        future_price=True,
        normalize=True,
    )

    obs, _ = env.reset(seed=0)

    for i in range(1, 7):
        load_index = env.cfg.obs_names.index(f"future_load_{i}")
        price_index = env.cfg.obs_names.index(f"future_price_{i}")

        expected_load = (
            env.data.columns[LOAD][i] / env.scales[LOAD]
        )
        expected_price = (
            env.data.columns[PRICE_CURRENT][i]
            / env.scales[PRICE_CURRENT]
        )

        assert obs[load_index] == pytest.approx(expected_load)
        assert obs[price_index] == pytest.approx(expected_price)


@pytest.mark.parametrize(
    "future_load,future_price",
    [
        (False, False),
        (True, False),
        (False, True),
        (True, True),
    ],
)
def test_full_episode_boundaries(future_load, future_price):
    """Full-split episodes must stop before the final six data rows."""

    n = 200
    horizon = 6

    env = make_test_env(
        n=n,
        horizon=horizon,
        future_load=future_load,
        future_price=future_price,
        episode_len=None,
    )

    obs, _ = env.reset(seed=0)

    assert env._end == n - horizon
    assert env._t == 0

    steps = 0
    truncated = False

    while not truncated:
        obs, _, terminated, truncated, _ = env.step(
            np.array([0.0])
        )
        steps += 1

        assert not terminated
        assert env.observation_space.contains(obs)

    assert steps == n - horizon
    assert env._t == n - horizon


def test_training_episode_length():
    """Training episodes should still contain 168 steps."""

    env = make_test_env(
        n=200,
        horizon=6,
        future_load=True,
        future_price=True,
        episode_len=168,
        random_start=True,
    )

    _, info = env.reset(seed=0)

    max_start = 200 - 6 - 168

    assert 0 <= info["start_index"] <= max_start
    assert env._end - env._start == 168

    steps = 0
    truncated = False

    while not truncated:
        _, _, _, truncated, _ = env.step(np.array([0.0]))
        steps += 1

    assert steps == 168


def test_invalid_start_index():
    """Starting too close to the dataset boundary should fail."""

    env = make_test_env(
        n=200,
        horizon=6,
        future_load=True,
        episode_len=168,
    )

    max_start = 200 - 6 - 168

    with pytest.raises(ValueError):
        env.reset(options={"start_index": max_start + 1})

    # The final valid starting index should work.
    _, info = env.reset(options={"start_index": max_start})

    assert info["start_index"] == max_start


def test_insufficient_data():
    """The dataset must contain more rows than the forecast horizon."""

    with pytest.raises(ValueError):
        make_test_env(
            n=6,
            horizon=6,
            future_load=True,
            episode_len=None,
        )


def test_original_environment_unchanged():
    """Horizon zero should preserve the original full dataset length."""

    env = make_test_env(
        n=200,
        horizon=0,
        future_load=False,
        future_price=False,
        episode_len=None,
    )

    obs, _ = env.reset(seed=0)

    assert obs.shape == (8,)
    assert env._end == 200
