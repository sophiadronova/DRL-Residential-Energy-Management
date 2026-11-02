"""Time-series container for the environment plus loaders and a synthetic generator.

Data contract (what the preprocessing notebook must produce, one row per hour):
    load    household demand in kW            (>= 0, no NaN)
    solar   household PV output in kW         (>= 0, no NaN)
    price   grid price, GBP/kWh (or GBP/MWh with price_unit="mwh")
    timestamp (optional) used for hour-of-day / month features and date-based splits

Any other numeric columns in the file (load forecast, wind, the other price series, ...) are kept
in `EnergyData.extra` by name.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .config import EnvConfig
from .constants import DEFAULT_DATA_PATH, TIMESTAMP, LOAD, PRICE_CURRENT, SOLAR, WIND, RENEWABLE, COLUMN_MAP

@dataclass
class EnergyData:
    columns: dict[str, np.ndarray]
    hour: np.ndarray  # 0..23
    month: np.ndarray  # 1..12
    timestamps: np.ndarray | None = None  # datetime64[ns], tz-naive (UTC wall time)

    def __post_init__(self) -> None:
        # convert columns to numpy arrays
        self.columns = {
            name: np.asarray(values, dtype=np.float64)
            for name, values in self.columns.items()            
        }

        self.hour = np.asarray(self.hour, dtype=np.int64)
        self.month = np.asarray(self.month, dtype=np.int64)

        # validate required columns
        for name in (LOAD, PRICE_CURRENT):
            if name not in self.columns:
                raise ValueError(f"Missing required column: {name}")
            
        n = len(self.columns[LOAD])

        # validate column lengths and values
        for name, values in self.columns.items():
            if len(values) != n:
                raise ValueError(f"{name} has length {len(values)}, expected {n}")
            if not np.all(np.isfinite(values)):
                raise ValueError(f"{name} contains NaN/inf")

        # validate time features
        if len(self.hour) != n or len(self.month) != n:
            raise ValueError("hour and month lengths must match data")
        if self.timestamps is not None and len(self.timestamps) != n:
            raise ValueError("timestamps length mismatch")        

        # validate non-negative energy values
        for name in (LOAD, SOLAR, WIND):
            if name in self.columns and (self.columns[name] < 0).any():
                raise ValueError(f"{name} must be non-negative")

    def __len__(self) -> int:
        return len(self.columns[LOAD])

    @classmethod
    def from_gb_household(cls, path: str = DEFAULT_DATA_PATH,
                          config: EnvConfig | None = None,) -> "EnergyData":
        """Load the file written by notebook 03 (data/gb_household.csv).
        Load household data using the selected environment configuration."""

        if config is None:
            config = EnvConfig()

        # df = pd.read_csv(path)
        df = path.copy() if isinstance(path, pd.DataFrame) else pd.read_csv(path)

        # required features + selected renewable sources + optional observations
        features = {
            LOAD,
            PRICE_CURRENT,
            *config.renewable_sources,
            *config.optional_obs,
        }

        # validate required dataset columns
        missing = [
            COLUMN_MAP[feature]
            for feature in features
            if COLUMN_MAP[feature] not in df.columns
        ]
        if missing:
            raise ValueError(f"Dataset is missing columns: {missing}")

        # load selected columns
        columns = {
            feature: df[COLUMN_MAP[feature]].to_numpy(dtype=np.float64)
            for feature in features
        }

        # load timestamps and derive time features
        if TIMESTAMP not in df.columns:
            raise ValueError("Dataset is missing timestamp column")

        ts = pd.to_datetime(df[TIMESTAMP], utc=True)

        hour = ts.dt.hour.to_numpy()
        month = ts.dt.month.to_numpy()
        timestamps = ts.dt.tz_localize(None).to_numpy()

        return cls(
            columns=columns,
            hour=hour,
            month=month,
            timestamps=timestamps,
        )

    # helpers
    def scales(self, config: EnvConfig) -> dict[str, float]:
        """Normalisation scales. Compute on TRAINING data and reuse for val/test envs."""
        def q(x: np.ndarray) -> float:
            return float(max(np.quantile(np.abs(x), 0.999), 1e-6))
        scales = {
            name : q(values)
            for name, values in self.columns.items()            
        }

        # to handle normalization of combined renewable resources since it's not a column
        if config.renewable_sources:
            renewable = sum(
                self.columns[source]
                for source in config.renewable_sources
            )
            scales[RENEWABLE] = q(renewable)

        return scales

    # def slice(self, start: int, stop: int) -> "EnergyData":
    #     sl = slice(start, stop)
    #     return EnergyData(
    #         columns = {
    #             name: values[sl]
    #             for name, values in self.columns.items()
    #         },
    #         hour = self.hour[sl],
    #         month = self.month[sl],
    #         timestamps = (
    #             None if self.timestamps is None
    #             else self.timestamps[sl]
    #         ),            
    #     )

    # def between(self, start: str, end: str) -> "EnergyData":
    #     """Rows with start <= timestamp < end, e.g. data.between('2015-01-01', '2018-01-01')."""
    #     if self.timestamps is None:
    #         raise ValueError("this dataset has no timestamps; use slice() instead")
    #     mask = (self.timestamps >= np.datetime64(start)) & (self.timestamps < np.datetime64(end))
    #     idx = np.flatnonzero(mask)
    #     if len(idx) == 0:
    #         raise ValueError(f"no rows between {start} and {end}")
    #     return self.slice(int(idx[0]), int(idx[-1]) + 1)

def split_data(df: pd.DataFrame):
    """Chronologically split household data into train, validation, and test sets."""

    df = df.copy()
    df[TIMESTAMP] = pd.to_datetime(df[TIMESTAMP], utc=True)

    train = df[df[TIMESTAMP].dt.year <= 2017].copy()
    val = df[df[TIMESTAMP].dt.year == 2018].copy()
    test = df[df[TIMESTAMP].dt.year == 2019].copy()

    return train, val, test






