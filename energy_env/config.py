"""Configuration dataclasses for the residential energy-management environment."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BatteryConfig:
    """Home battery parameters.

    Assumed household (5 kWh, 2.5 kW, 90% round trip)
    SoC window used in Wu et al. (Applied Energy 2026), 10-95%.
    """

    capacity_kwh: float = 5.0
    max_power_kw: float = 2.5  # max charge power AND max discharge power
    round_trip_efficiency: float = 0.90
    soc_min: float = 0.10
    soc_max: float = 0.95
    initial_soc: float = 0.50

    def __post_init__(self) -> None:
        if self.capacity_kwh <= 0 or self.max_power_kw <= 0:
            raise ValueError("capacity_kwh and max_power_kw must be positive")
        if not 0 < self.round_trip_efficiency <= 1:
            raise ValueError("round_trip_efficiency must be in (0, 1]")
        if not 0 <= self.soc_min < self.soc_max <= 1:
            raise ValueError("need 0 <= soc_min < soc_max <= 1")
        if not self.soc_min <= self.initial_soc <= self.soc_max:
            raise ValueError("initial_soc must lie within [soc_min, soc_max]")

    @property
    def one_way_efficiency(self) -> float:
        """Efficiency applied separately to charging and discharging (sqrt of round trip)."""
        return self.round_trip_efficiency ** 0.5


@dataclass(frozen=True)
class EnvConfig:
    battery: BatteryConfig = field(default_factory=BatteryConfig)
    action_mode: str = "discrete"  # "discrete" (charge/idle/discharge) or "continuous" in [-1, 1]
    episode_len: int | None = 168  # hours per episode; None = one pass over the whole dataset
    random_start: bool = True  # sample the episode start uniformly (training); False = start at 0
    random_initial_soc: bool = False
    dt_hours: float = 1.0
    allow_export: bool = False  # stretch goal: sell surplus solar to the grid
    export_price_ratio: float = 0.5  # export price = ratio * the current import price
    reward_scale: float = 1.0  # reward = -cost * reward_scale (cost itself is in GBP)
    normalize_obs: bool = True

    def __post_init__(self) -> None:
        if self.action_mode not in ("discrete", "continuous"):
            raise ValueError("action_mode must be 'discrete' or 'continuous'")
        if self.episode_len is not None and self.episode_len < 1:
            raise ValueError("episode_len must be >= 1 or None")
        if self.dt_hours <= 0:
            raise ValueError("dt_hours must be positive")
