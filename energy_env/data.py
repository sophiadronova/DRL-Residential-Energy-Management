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
from .constants import LOAD, PRICE_CURRENT, SOLAR, WIND, RENEWABLE, COLUMN_MAP

@dataclass
class EnergyData:
    # load_kw: np.ndarray
    # solar_kw: np.ndarray
    # price: np.ndarray  # GBP per kWh
    columns: dict[str, np.ndarray]
    hour: np.ndarray  # 0..23
    month: np.ndarray  # 1..12
    timestamps: np.ndarray | None = None  # datetime64[ns], tz-naive (UTC wall time)

    # extra hourly columns kept by name (same length, finite, units as in the source file)
    # extra: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        # self.load_kw = np.asarray(self.load_kw, dtype=np.float64)
        # self.solar_kw = np.asarray(self.solar_kw, dtype=np.float64)
        # self.price = np.asarray(self.price, dtype=np.float64)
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

        # self.extra = {name: np.asarray(col, dtype=np.float64) for name, col in self.extra.items()}
        # for name, col in self.extra.items():
        #     if len(col) != n:
        #         raise ValueError(f"extra column {name!r} has length {len(col)}, expected {n}")
        #     if not np.all(np.isfinite(col)):
        #         raise ValueError(f"extra column {name!r} contains NaN/inf")

    def __len__(self) -> int:
        return len(self.columns[LOAD])

    # construction
    # @classmethod
    # def from_dataframe(cls, df: pd.DataFrame, price_unit: str = "kwh",
    #                    timestamp_col: str = "timestamp", keep_extra: bool = True) -> "EnergyData":
    #     """Build from a dataframe with columns load, solar, price (+ optional timestamp).

    #     With keep_extra=True every other numeric column is stored in `.extra` as-is (the price_unit
    #     conversion applies only to `price`).
    #     """
    #     missing = [c for c in ("load", "solar", "price") if c not in df.columns]
    #     if missing:
    #         raise ValueError(f"dataframe is missing columns: {missing}")
    #     price = df["price"].to_numpy(dtype=np.float64)
    #     unit = price_unit.lower()
    #     if unit == "mwh":
    #         price = price / 1000.0
    #     elif unit != "kwh":
    #         raise ValueError("price_unit must be 'kwh' or 'mwh'")

    #     ts = None
    #     if timestamp_col in df.columns:
    #         ts = pd.to_datetime(df[timestamp_col], utc=True)
    #     elif isinstance(df.index, pd.DatetimeIndex):
    #         ts = pd.Series(pd.to_datetime(df.index, utc=True))
    #     if ts is not None:
    #         ts = ts.reset_index(drop=True)
    #         hour = ts.dt.hour.to_numpy()
    #         month = ts.dt.month.to_numpy()
    #         stamps = ts.dt.tz_localize(None).to_numpy()
    #     else: 
    #         idx = np.arange(len(df))
    #         hour = idx % 24
    #         month = np.minimum(idx // (24 * 30), 11) + 1
    #         stamps = None
    #     extra = {}
    #     if keep_extra:
    #         used = {"load", "solar", "price", timestamp_col}
    #         extra = {c: df[c].to_numpy(dtype=np.float64) for c in df.columns
    #                  if c not in used and pd.api.types.is_numeric_dtype(df[c])}
    #     return cls(df["load"].to_numpy(), df["solar"].to_numpy(), price, hour, month, stamps, extra)

    # @classmethod
    # def from_gb_household(cls, path: str = "data/gb_household.csv",
    #                       price_col: str = "price_current_per_kwh",
    #                       include_wind: bool = False) -> "EnergyData":
    #     """Load the file written by notebook 03 (data/gb_household.csv).

    #     Used by the environment: load_kw, solar_generation_kw (+ wind_generation_kw if include_wind)
    #     and `price_col` (default price_current_per_kwh; use "price_day_ahead_per_kwh" for the
    #     day-ahead series). Every other column is kept in `.extra` under its CSV name, e.g.
    #     load_forecast_kw, wind_generation_kw and whichever price series was not chosen.
    #     """
    #     df = pd.read_csv(path)
    #     renewable = df["solar_generation_kw"]
    #     if include_wind:
    #         renewable = renewable + df["wind_generation_kw"]
    #     out = pd.DataFrame({"timestamp": df["timestamp"], "load": df["load_kw"],
    #                         "solar": renewable, "price": df[price_col]})
    #     for c in df.columns:
    #         if c in ("timestamp", "load_kw", price_col):
    #             continue
    #         if c == "solar_generation_kw" and not include_wind:
    #             continue  # identical to the solar channel, no need to store twice
    #         out[c] = df[c]
    #     return cls.from_dataframe(out, price_unit="kwh")

    @classmethod
    def from_gb_household(cls, path: str = "data/gb_household.csv",
                          config: EnvConfig | None = None,) -> "EnergyData":
        """Load the file written by notebook 03 (data/gb_household.csv).
        Load household data using the selected environment configuration."""

        if config is None:
            config = EnvConfig()

        df = pd.read_csv(path)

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
        if "timestamp" not in df.columns:
            raise ValueError("Dataset is missing timestamp column")

        ts = pd.to_datetime(df["timestamp"], utc=True)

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
    def slice(self, start: int, stop: int) -> "EnergyData":
        sl = slice(start, stop)
        # return EnergyData(self.load_kw[sl], self.solar_kw[sl], self.price[sl], self.hour[sl],
        #                   self.month[sl], None if self.timestamps is None else self.timestamps[sl],
        #                   {name: col[sl] for name, col in self.extra.items()})
        return EnergyData(
            columns = {
                name: values[sl]
                for name, values in self.columns.items()
            },
            hour = self.hour[sl],
            month = self.month[sl],
            timestamps = (
                None if self.timestamps is None
                else self.timestamps[sl]
            ),            
        )

    def between(self, start: str, end: str) -> "EnergyData":
        """Rows with start <= timestamp < end, e.g. data.between('2015-01-01', '2018-01-01')."""
        if self.timestamps is None:
            raise ValueError("this dataset has no timestamps; use slice() instead")
        mask = (self.timestamps >= np.datetime64(start)) & (self.timestamps < np.datetime64(end))
        idx = np.flatnonzero(mask)
        if len(idx) == 0:
            raise ValueError(f"no rows between {start} and {end}")
        return self.slice(int(idx[0]), int(idx[-1]) + 1)

    def scales(self, config: EnvConfig) -> dict[str, float]:
        """Normalisation scales. Compute on TRAINING data and reuse for val/test envs."""
        def q(x: np.ndarray) -> float:
            return float(max(np.quantile(np.abs(x), 0.999), 1e-6))
        # return {"solar": q(self.solar_kw), "load": q(self.load_kw), "price": q(self.price)}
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

# can remove this or use it for unit test
def make_synthetic_data(n_days: int = 730, seed: int = 0, annual_load_kwh: float = 2500.0,
                        annual_solar_kwh: float = 2700.0) -> EnergyData:
    """Plausible fake household + price series so the env is usable before real data is ready.

    For tests and debugging.
    """
    rng = np.random.default_rng(seed)
    n = n_days * 24
    t = np.arange(n)
    hour = t % 24
    day = t // 24
    doy = day % 365
    season = 0.5 + 0.5 * np.cos(2 * np.pi * (doy - 172) / 365)  # 1 at midsummer, 0 at midwinter

    # solar: daylight bell, longer + stronger in summer, per-day cloudiness
    half_day = 4.0 + 3.5 * season
    x = (hour + 0.5 - 12.0) / half_day
    clear = np.where(np.abs(x) < 1, np.clip(np.cos(np.pi * x / 2), 0.0, None) ** 1.3, 0.0)
    cloud = np.repeat(rng.beta(2.0, 1.4, size=n_days), 24)
    solar = clear * (0.35 + 0.65 * season) * cloud * np.clip(1 + 0.1 * rng.normal(size=n), 0, None)
    solar = solar * (annual_solar_kwh / (solar.sum() / n_days * 365))

    # load: evening/morning peaks, winter-heavy, lognormal noise
    shape = np.array([0.55, 0.5, 0.5, 0.5, 0.55, 0.7, 1.1, 1.5, 1.3, 1.0, 0.9, 0.9,
                      1.0, 0.95, 0.9, 1.0, 1.3, 1.9, 2.1, 2.0, 1.7, 1.3, 0.9, 0.65])
    load = shape[hour] * (1.0 + 0.25 * (1 - season)) * np.exp(0.25 * rng.normal(size=n))
    load = load * (annual_load_kwh / (load.sum() / n_days * 365))

    # price (GBP/kWh): night trough, 17-19h peak, AR(1) daily level, rare spikes/negatives
    diurnal = np.where((hour >= 16) & (hour <= 19), 0.045, 0.0) + np.where(hour <= 5, -0.012, 0.0)
    level = np.zeros(n_days)
    for d in range(1, n_days):
        level[d] = 0.9 * level[d - 1] + 0.006 * rng.normal()
    price = 0.045 + 0.012 * (1 - season) + np.repeat(level, 24) + diurnal \
        + 0.006 * rng.normal(size=n)
    price = price + np.where(rng.random(n) < 0.002, rng.uniform(0.05, 0.12, size=n), 0.0)
    price = price - np.where(rng.random(n) < 0.002, rng.uniform(0.03, 0.06, size=n), 0.0)
    price = np.clip(price, -0.05, 0.20)

    month = np.minimum(doy // 31, 11) + 1
    stamps = (np.datetime64("2018-01-01T00:00") + t.astype("timedelta64[h]")).astype("datetime64[ns]")
    # return EnergyData(load, solar, price, hour, month, stamps)
    return EnergyData(
        columns={
            LOAD: load,
            SOLAR: solar,
            PRICE_CURRENT: price,
        },
        hour=hour,
        month=month,
        timestamps=stamps,
    )
