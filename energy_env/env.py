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

ACTION_CHARGE, ACTION_IDLE, ACTION_DISCHARGE = 0, 1, 2
_DISCRETE_LEVEL = {ACTION_CHARGE: 1.0, ACTION_IDLE: 0.0, ACTION_DISCHARGE: -1.0}

OBS_NAMES = ("solar", "load", "soc", "price", "hour_sin", "hour_cos", "month_sin", "month_cos")


class EnergyManagementEnv(gym.Env):
    """Residential energy management with a home battery.

    Observation (float32, 8): solar, load, battery SoC, price, sin/cos hour, sin/cos month.
        solar/load/price are divided by `scales` when config.normalize_obs is True. The agent only
        sees the CURRENT hour, no forecasts (they are a later experiment).
    Actions:
        discrete   : 0 = charge, 1 = idle, 2 = discharge, each at the battery's max power
        continuous : Box(-1, 1, (1,)); +1 = charge at max power, -1 = discharge at max power
    Reward: -(grid_import_kwh * price - grid_export_kwh * price * export_price_ratio) * reward_scale
    Episodes never terminate; they are truncated after `episode_len` hours (time limit), so
    value-based methods should still bootstrap from the last next-state.
    """

    metadata = {"render_modes": []}

    def __init__(self, data: EnergyData, config: EnvConfig | None = None,
                 scales: dict[str, float] | None = None) -> None:
        super().__init__()
        self.data = data
        self.cfg = config or EnvConfig()
        self._bat = self.cfg.battery
        self._n = len(data)
        if self.cfg.episode_len is not None and self.cfg.episode_len > self._n:
            raise ValueError(f"episode_len {self.cfg.episode_len} > dataset length {self._n}")
        self._scales = dict(scales) if scales is not None else data.scales()

        if self.cfg.action_mode == "discrete":
            self.action_space = spaces.Discrete(3)
        else:
            self.action_space = spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(len(OBS_NAMES),), dtype=np.float32)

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

    def raw_state(self) -> dict[str, float]:
        """Un-normalised current state. Used for rule-based policies and plotting."""
        t = min(self._t, self._n - 1)
        return {"solar_kw": float(self.data.solar_kw[t]), "load_kw": float(self.data.load_kw[t]),
                "price": float(self.data.price[t]), "soc": self.soc, "t": t}

    # gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        options = options or {}
        length = self._n if self.cfg.episode_len is None else self.cfg.episode_len
        if "start_index" in options:
            start = int(options["start_index"])
            if not 0 <= start <= self._n - length:
                raise ValueError(f"start_index must be in [0, {self._n - length}]")
        elif self.cfg.random_start and length < self._n:
            start = int(self.np_random.integers(0, self._n - length + 1))
        else:
            start = 0
        self._start, self._t, self._end = start, start, start + length

        if self.cfg.random_initial_soc:
            soc0 = float(self.np_random.uniform(self._bat.soc_min, self._bat.soc_max))
        else:
            soc0 = self._bat.initial_soc
        self._energy = soc0 * self._bat.capacity_kwh
        self._ep = {k: 0.0 for k in ("cost", "grid_import_kwh", "grid_export_kwh", "curtailed_kwh",
                                     "solar_kwh", "solar_used_kwh", "solar_exported_kwh", "load_kwh",
                                     "battery_charge_kwh", "battery_discharge_kwh")}
        return self._obs(self._t), {"t": self._t, "start_index": start}

    def step(self, action):
        if self._t >= self._end:
            raise RuntimeError("episode finished - call reset()")
        t, dt = self._t, self.cfg.dt_hours
        solar, load, price = (float(self.data.solar_kw[t]), float(self.data.load_kw[t]),
                              float(self.data.price[t]))

        cmd_kw = self._action_level(action) * self._bat.max_power_kw
        if cmd_kw >= 0.0:  # charge: bus power in, eta * bus power stored
            headroom_kwh = self._e_max - self._energy
            p_bus = max(0.0, min(cmd_kw, headroom_kwh / (self._eta * dt)))
            self._energy += p_bus * dt * self._eta
            battery_kw = p_bus
        else:  # discharge: stored energy / eta leaves storage
            p_limit = (self._energy - self._e_min) * self._eta / dt
            if not self.cfg.allow_export:  # without export the battery can only serve the house
                p_limit = min(p_limit, max(load - solar, 0.0))
            p_bus = max(0.0, min(-cmd_kw, p_limit))
            self._energy -= p_bus * dt / self._eta
            battery_kw = -p_bus
        self._energy = min(max(self._energy, self._e_min), self._e_max)  # float drift

        net_kw = load - solar + battery_kw  # >0: need the grid, <0: surplus solar
        grid_import = max(net_kw, 0.0) * dt
        surplus = max(-net_kw, 0.0) * dt
        if self.cfg.allow_export:
            grid_export, curtailed = surplus, 0.0
        else:
            grid_export, curtailed = 0.0, surplus

        cost = grid_import * price - grid_export * price * self.cfg.export_price_ratio
        reward = -cost * self.cfg.reward_scale

        solar_kwh = solar * dt
        # solar is assumed to serve the load and battery charging first; anything beyond is surplus
        solar_used = min(solar_kwh, (load + max(battery_kw, 0.0)) * dt)
        solar_exported = min(grid_export, solar_kwh - solar_used)
        ep = self._ep
        ep["cost"] += cost
        ep["grid_import_kwh"] += grid_import
        ep["grid_export_kwh"] += grid_export
        ep["curtailed_kwh"] += curtailed
        ep["solar_kwh"] += solar_kwh
        ep["solar_used_kwh"] += solar_used
        ep["solar_exported_kwh"] += solar_exported
        ep["load_kwh"] += load * dt
        ep["battery_charge_kwh"] += max(battery_kw, 0.0) * dt
        ep["battery_discharge_kwh"] += max(-battery_kw, 0.0) * dt

        self._t += 1
        truncated = self._t >= self._end
        info = {"t": t, "solar_kw": solar, "load_kw": load, "price": price,
                "battery_kw": battery_kw, "grid_import_kwh": grid_import,
                "grid_export_kwh": grid_export, "curtailed_kwh": curtailed,
                "solar_used_kwh": solar_used, "cost": cost, "soc": self.soc}
        if truncated:
            summary = dict(ep)
            summary["final_soc"] = self.soc
            sk = summary["solar_kwh"]
            # self-consumption: solar that served the load or went into the battery
            summary["solar_self_consumption"] = summary["solar_used_kwh"] / sk if sk > 0 else float("nan")
            # utilization: self-consumption plus solar sold to the grid (nothing wasted)
            summary["renewable_utilization"] = (
                (summary["solar_used_kwh"] + summary["solar_exported_kwh"]) / sk if sk > 0 else float("nan"))
            info["episode"] = summary
        return self._obs(self._t), float(reward), False, truncated, info

    def _action_level(self, action) -> float:
        if self.cfg.action_mode == "discrete":
            return _DISCRETE_LEVEL[int(action)]
        return float(np.clip(np.asarray(action, dtype=np.float64).reshape(-1)[0], -1.0, 1.0))

    def _obs(self, t: int) -> np.ndarray:
        t = min(t, self._n - 1)  # final next-state after truncation reuses the last row
        solar, load, price = (self.data.solar_kw[t], self.data.load_kw[t], self.data.price[t])
        if self.cfg.normalize_obs:
            solar, load, price = (solar / self._scales["solar"], load / self._scales["load"],
                                  price / self._scales["price"])
        ah = 2 * math.pi * self.data.hour[t] / 24
        am = 2 * math.pi * (self.data.month[t] - 1) / 12
        return np.array([solar, load, self.soc, price, math.sin(ah), math.cos(ah),
                         math.sin(am), math.cos(am)], dtype=np.float32)


def make_env(data: EnergyData, scales: dict[str, float] | None = None, **config_kwargs):
    battery = config_kwargs.pop("battery", None)
    cfg = EnvConfig(**config_kwargs) if battery is None else EnvConfig(battery=battery, **config_kwargs)
    return EnergyManagementEnv(data, cfg, scales)
