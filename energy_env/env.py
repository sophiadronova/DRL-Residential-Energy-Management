"""Gymnasium environment: household with solar + battery + grid connection.

Each step is one hour. The agent chooses a battery action; the environment then
  1. applies the action subject to power / SoC limits and charge-discharge losses,
  2. balances the household bus (solar + battery discharge + grid = load + battery charge + losses),
  3. charges the household for grid imports (and pays for exports if enabled),
  4. returns reward = -cost.

Battery rules: charging may draw from the grid (arbitrage is allowed); discharging is limited to the
household's net demand (load - solar) unless export is enabled, so a fixed-power "discharge" never
burns stored energy into a small load.

Energy balance on the bus every step (kWh):
    solar + grid_import + battery_discharge == load + battery_charge + curtailed + grid_export
"""
from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .config import EnvConfig
from .data import EnergyData

from .constants import (
    LOAD,
    PRICE_CURRENT,
    SOC,
    RENEWABLE,
    SOLAR,
    WIND,
    LOAD_FORECAST,
    PRICE_DAY_AHEAD,
    HOUR_SIN,
    HOUR_COS,
    MONTH_SIN,
    MONTH_COS,
    DISCRETE,
    BATTERY,
    ACTION_CHARGE,
    ACTION_IDLE,
    ACTION_DISCHARGE,
)

_DISCRETE_LEVEL = {ACTION_CHARGE: 1.0, ACTION_IDLE: 0.0, ACTION_DISCHARGE: -1.0}

# OBS_NAMES = ("solar", "load", "soc", "price", "hour_sin", "hour_cos", "month_sin", "month_cos")


class EnergyManagementEnv(gym.Env):
    # """Residential energy management with a home battery.

    # Observation (float32, 8): solar, load, battery SoC, price, sin/cos hour, sin/cos month.
    #     solar/load/price are divided by `scales` when config.normalize_obs is True. The agent only
    #     sees the CURRENT hour, no forecasts (they are a later experiment).
    # Actions:
    #     discrete   : 0 = charge, 1 = idle, 2 = discharge, each at the battery's max power
    #     continuous : Box(-1, 1, (1,)); +1 = charge at max power, -1 = discharge at max power
    # Reward: -(grid_import_kwh * price - grid_export_kwh * price * export_price_ratio) * reward_scale
    # Episodes never terminate; they are truncated after `episode_len` hours (time limit), so
    # value-based methods should still bootstrap from the last next-state.
    # """
    """Residential energy management with configurable renewable sources and battery storage.

    Observations are determined by config.obs_names and may include
    load forecasts and day-ahead electricity prices.

    Actions:
        discrete: 0 = charge, 1 = idle, 2 = discharge
        continuous: [-1, 1], positive = charge, negative = discharge

    Reward: negative net electricity cost, scaled by reward_scale.
    """

    metadata = {"render_modes": []}

    def __init__(self, data: EnergyData, config: EnvConfig | None = None,
                 scales: dict[str, float] | None = None) -> None:
        super().__init__()
        self.data = data
        self.cfg = config or EnvConfig()
        # validation check
        required = {
            LOAD,
            PRICE_CURRENT,
            *self.cfg.renewable_sources,
            *self.cfg.optional_obs,
        }

        missing = required - self.data.columns.keys()

        if missing:
            raise ValueError(f"EnergyData missing required features: {missing}")

        self._bat = self.cfg.battery

        self._n = len(data)
        self._available_steps = self._n - self.cfg.forecast_horizon
        if self._available_steps <= 0:
            raise ValueError("Dataset is too short for the forecast horizon")
        if self.cfg.episode_len is not None and self.cfg.episode_len > self._available_steps:
            raise ValueError(f"episode_len {self.cfg.episode_len} > available steps {self._available_steps}")
        
        self._scales = dict(scales) if scales is not None else data.scales(self.cfg)

        if self.cfg.action_mode == DISCRETE:
            self.action_space = spaces.Discrete(3)
        else:
            self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)

        # self.observation_space = spaces.Box(-np.inf, np.inf, shape=(len(OBS_NAMES),), dtype=np.float32)
        self.observation_space = spaces.Box(
            low = -np.inf,
            high = np.inf,
            shape = (len(self.cfg.obs_names),),
            dtype = np.float32,
        )

        self._e_min = self._bat.soc_min * self._bat.capacity_kwh
        self._e_max = self._bat.soc_max * self._bat.capacity_kwh
        self._eta = self._bat.one_way_efficiency
        self._t = 0
        self._start = 0
        self._end = 0
        self._energy = 0.0
        self._ep: dict[str, float] = {}

    # properties
    @property
    def soc(self) -> float:
        return self._energy / self._bat.capacity_kwh

    @property
    def scales(self) -> dict[str, float]:
        return dict(self._scales)

    # new renewable method to get total renewable energy generation
    def _renewable(self, t: int) -> float:
        """Return total generation (kW) from enabled renewable sources."""
        return sum(
            float(self.data.columns[source][t])
            for source in self.cfg.renewable_sources
        )

    def raw_state(self) -> dict[str, float]:
        """Un-normalised current state. Used for rule-based policies and plotting."""
        t = min(self._t, self._n - 1)
        # return {"solar_kw": float(self.data.solar_kw[t]), "load_kw": float(self.data.load_kw[t]),
        #         "price": float(self.data.price[t]), "soc": self.soc, "t": t}
        return {
            "renewable_kw": self._renewable(t),
            "load_kw": float(self.data.columns[LOAD][t]),
            "price": float(self.data.columns[PRICE_CURRENT][t]),
            "soc": self.soc,
            "t": t,
        }
    
    # gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}

        length = self._available_steps if self.cfg.episode_len is None else self.cfg.episode_len
        max_start = self._available_steps - length

        if "start_index" in options:
            start = int(options["start_index"])
            if not 0 <= start <= max_start:
                raise ValueError(f"start_index must be in [0, {max_start}]")
        elif self.cfg.random_start and max_start > 0:
            start = int(self.np_random.integers(0, max_start + 1))
        else:
            start = 0

        self._start, self._t, self._end = start, start, start + length

        if self.cfg.random_initial_soc:
            soc0 = float(self.np_random.uniform(self._bat.soc_min, self._bat.soc_max))
        else:
            soc0 = self._bat.initial_soc
        self._energy = soc0 * self._bat.capacity_kwh
        self._ep = {k: 0.0 for k in ("cost", "grid_import_kwh", "grid_export_kwh", "curtailed_kwh",
                                     "renewable_kwh", "renewable_used_kwh", "renewable_exported_kwh", "load_kwh",
                                     "battery_charge_kwh", "battery_discharge_kwh")}
        return self._obs(self._t), {"t": self._t, "start_index": start}

    def step(self, action):
        if self._t >= self._end:
            raise RuntimeError("episode finished - call reset()")
        t, dt = self._t, self.cfg.dt_hours
        # solar, load, price = (float(self.data.solar_kw[t]), float(self.data.load_kw[t]),
        #                       float(self.data.price[t]))
        renewable = self._renewable(t)
        load = float(self.data.columns[LOAD][t])
        price = float(self.data.columns[PRICE_CURRENT][t])

        cmd_kw = self._action_level(action) * self._bat.max_power_kw
        if cmd_kw >= 0.0:  # charge: bus power in, eta * bus power stored
            headroom_kwh = self._e_max - self._energy
            p_bus = max(0.0, min(cmd_kw, headroom_kwh / (self._eta * dt)))
            self._energy += p_bus * dt * self._eta
            battery_kw = p_bus
        else:  # discharge: stored energy / eta leaves storage
            p_limit = (self._energy - self._e_min) * self._eta / dt
            if not self.cfg.allow_export:  # without export the battery can only serve the house
                # p_limit = min(p_limit, max(load - solar, 0.0))
                p_limit = min(p_limit, max(load - renewable, 0.0))
            p_bus = max(0.0, min(-cmd_kw, p_limit))
            self._energy -= p_bus * dt / self._eta
            battery_kw = -p_bus
        self._energy = min(max(self._energy, self._e_min), self._e_max)  # float drift

        # net_kw = load - solar + battery_kw  # >0: need the grid, <0: surplus solar
        net_kw = load - renewable + battery_kw # >0: need the grid, <0: surplus solar
        grid_import = max(net_kw, 0.0) * dt
        surplus = max(-net_kw, 0.0) * dt
        if self.cfg.allow_export:
            grid_export, curtailed = surplus, 0.0
        else:
            grid_export, curtailed = 0.0, surplus

        cost = grid_import * price - grid_export * price * self.cfg.export_price_ratio
        reward = -cost * self.cfg.reward_scale

        # solar_kwh = solar * dt
        # # solar is assumed to serve the load and battery charging first; anything beyond is surplus
        # solar_used = min(solar_kwh, (load + max(battery_kw, 0.0)) * dt)
        # solar_exported = min(grid_export, solar_kwh - solar_used)

        renewable_kwh = renewable * dt
        renewable_used = min(
            renewable_kwh,
            (load + max(battery_kw, 0.0)) * dt
        )
        renewable_exported = min(
            grid_export,
            renewable_kwh - renewable_used
        )

        ep = self._ep
        ep["cost"] += cost
        ep["grid_import_kwh"] += grid_import
        ep["grid_export_kwh"] += grid_export
        ep["curtailed_kwh"] += curtailed
        # ep["solar_kwh"] += solar_kwh
        # ep["solar_used_kwh"] += solar_used
        # ep["solar_exported_kwh"] += solar_exported
        ep["renewable_kwh"] += renewable_kwh
        ep["renewable_used_kwh"] += renewable_used
        ep["renewable_exported_kwh"] += renewable_exported

        ep["load_kwh"] += load * dt
        ep["battery_charge_kwh"] += max(battery_kw, 0.0) * dt
        ep["battery_discharge_kwh"] += max(-battery_kw, 0.0) * dt

        self._t += 1
        truncated = self._t >= self._end
        info = {"t": t, "renewable_kw": renewable, "load_kw": load, "price": price,
                "battery_kw": battery_kw, "grid_import_kwh": grid_import,
                "grid_export_kwh": grid_export, "curtailed_kwh": curtailed,
                "renewable_used_kwh": renewable_used, "cost": cost, "soc": self.soc}
        if truncated:
            summary = dict(ep)
            summary["final_soc"] = self.soc
            rk = summary["renewable_kwh"]
            # self-consumption: renewable energy used by the household or battery
            summary["renewable_self_consumption"] = (
                summary["renewable_used_kwh"] / rk
                if rk > 0 else float("nan")
            )
            # utilization: renewable energy consumed or exported instead of curtailed
            summary["renewable_utilization"] = (
                (summary["renewable_used_kwh"] + summary["renewable_exported_kwh"]) / rk
                if rk > 0 else float("nan")
            )
            info["episode"] = summary
        return self._obs(self._t), float(reward), False, truncated, info

    def _action_level(self, action) -> float:
        if self.cfg.action_mode == DISCRETE:
            return _DISCRETE_LEVEL[int(action)]
        return float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))

    def _obs(self, t: int) -> np.ndarray:
        """Build the observation using the configured features."""
        t = min(t, self._available_steps - 1)

        # dataset features
        values = {
            name: float(column[t])
            for name, column in self.data.columns.items()
        }

        # combined renewable generation
        if self.cfg.renewable_sources:
            values[RENEWABLE] = sum(
                values[source]
                for source in self.cfg.renewable_sources
            )

        # battery state
        values[SOC] = self.soc

        # cyclical time features
        ah = 2 * math.pi * self.data.hour[t] / 24
        am = 2 * math.pi * (self.data.month[t] - 1) / 12

        values[HOUR_SIN] = math.sin(ah)
        values[HOUR_COS] = math.cos(ah)
        values[MONTH_SIN] = math.sin(am)
        values[MONTH_COS] = math.cos(am)

        # actual future load values
        if self.cfg.future_load:
            for i in range(1, self.cfg.forecast_horizon + 1):
                values[f"future_load_{i}"] = float(self.data.columns[LOAD][t + i])

        # actual future electrcity prices
        if self.cfg.future_price:
            for i in range(1, self.cfg.forecast_horizon + 1):
                values[f"future_price_{i}"] = float(self.data.columns[PRICE_CURRENT][t + i])

        # construct observations in the configured order
        obs = []
        for name in self.cfg.obs_names:
            value = values[name]

            if self.cfg.normalize_obs:
                if name.startswith("future_load_"):
                    value /= self._scales[LOAD]
                elif name.startswith("future_price_"):
                    value /= self._scales[PRICE_CURRENT]
                elif name in self._scales:
                    value /= self._scales[name]

            obs.append(value)

        return np.asarray(obs, dtype=np.float32)


def make_env(data: EnergyData, scales: dict[str, float] | None = None, **config_kwargs):
    battery = config_kwargs.pop(BATTERY, None)
    cfg = EnvConfig(**config_kwargs) if battery is None else EnvConfig(battery=battery, **config_kwargs)
    return EnergyManagementEnv(data, cfg, scales)
