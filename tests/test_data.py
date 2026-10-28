import numpy as np
import pandas as pd
import pytest

from energy_env.config import EnvConfig
from energy_env.data import EnergyData
from energy_env.constants import (
    LOAD, PRICE_CURRENT, SOLAR, WIND,
    LOAD_FORECAST, RENEWABLE,
)


@pytest.fixture
def sample_data():
    """Create a small EnergyData object for testing."""
    timestamps = pd.date_range(
        "2019-01-01", periods=24, freq="h"
    )

    return EnergyData(
        columns={
            LOAD: np.full(24, 1.0),
            PRICE_CURRENT: np.full(24, 0.2),
            SOLAR: np.linspace(0, 2, 24),
            WIND: np.full(24, 0.5),
        },
        hour=timestamps.hour.to_numpy(),
        month=timestamps.month.to_numpy(),
        timestamps=timestamps.to_numpy(),
    )


def test_data_validation(sample_data):
    assert len(sample_data) == 24
    assert LOAD in sample_data.columns
    assert PRICE_CURRENT in sample_data.columns

    # Missing required feature
    with pytest.raises(ValueError):
        EnergyData(
            columns={LOAD: np.ones(5)},
            hour=np.arange(5),
            month=np.ones(5),
        )

    # Inconsistent column lengths
    with pytest.raises(ValueError):
        EnergyData(
            columns={
                LOAD: np.ones(5),
                PRICE_CURRENT: np.ones(4),
            },
            hour=np.arange(5),
            month=np.ones(5),
        )

    # Negative load
    with pytest.raises(ValueError):
        EnergyData(
            columns={
                LOAD: np.array([-1.0, 1.0]),
                PRICE_CURRENT: np.ones(2),
            },
            hour=np.array([0, 1]),
            month=np.array([1, 1]),
        )


def test_data_slice(sample_data):
    subset = sample_data.slice(5, 10)

    assert len(subset) == 5
    assert subset.hour[0] == 5
    assert subset.hour[-1] == 9
    assert subset.columns[LOAD][0] == 1.0


def test_data_between(sample_data):
    subset = sample_data.between(
        "2019-01-01 05:00:00",
        "2019-01-01 10:00:00",
    )

    assert len(subset) == 5
    assert subset.hour[0] == 5
    assert subset.hour[-1] == 9


def test_normalization_scales(sample_data):
    cfg = EnvConfig(
        renewable_sources=(SOLAR, WIND),
    )

    scales = sample_data.scales(cfg)

    assert LOAD in scales
    assert PRICE_CURRENT in scales
    assert RENEWABLE in scales

    assert scales[LOAD] == pytest.approx(1.0)
    assert scales[PRICE_CURRENT] == pytest.approx(0.2)

    # Combined renewable scale should use solar + wind
    combined = (
        sample_data.columns[SOLAR]
        + sample_data.columns[WIND]
    )

    expected = max(np.quantile(np.abs(combined), 0.999), 1e-6)

    assert scales[RENEWABLE] == pytest.approx(expected)


def test_csv_loading(tmp_path):
    """Verify configuration-dependent CSV loading."""
    df = pd.DataFrame({
        "timestamp": pd.date_range(
            "2019-01-01", periods=3, freq="h", tz="UTC"
        ),
        "load_kw": [1.0, 1.2, 0.8],
        "price_current_per_kwh": [0.1, 0.2, 0.3],
        "solar_generation_kw": [0.0, 0.5, 1.0],
        "wind_generation_kw": [0.2, 0.3, 0.4],
        "load_forecast_kw": [1.1, 1.3, 0.9],
    })

    path = tmp_path / "household.csv"
    df.to_csv(path, index=False)

    cfg = EnvConfig(
        renewable_sources=(SOLAR, WIND),
        optional_obs=(LOAD_FORECAST,),
    )

    data = EnergyData.from_gb_household(path, cfg)

    assert len(data) == 3
    assert set(data.columns) == {
        LOAD, PRICE_CURRENT, SOLAR, WIND, LOAD_FORECAST
    }

    assert np.allclose(data.columns[SOLAR], [0.0, 0.5, 1.0])
    assert np.array_equal(data.hour, [0, 1, 2])
    assert np.array_equal(data.month, [1, 1, 1])

    # Test loading without renewable sources or optional observations
    cfg_minimal = EnvConfig(renewable_sources=())
    minimal = EnergyData.from_gb_household(path, cfg_minimal)

    assert set(minimal.columns) == {LOAD, PRICE_CURRENT}