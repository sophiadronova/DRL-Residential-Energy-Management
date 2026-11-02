"""Plug rule-based agents (agents/) into the harness."""
from __future__ import annotations

import numpy as np
import pandas as pd

from energy_env.constants import PRICE_CURRENT

from .evaluate import evaluate
from .splits import Splits, make_envs

# (low, high) price percentiles tried when tuning
QUANTILE_PAIRS = ((0.10, 0.90), (0.15, 0.85), (0.20, 0.80), (0.25, 0.75), (0.30, 0.70))


def as_policy(agent):
    """Wrap agent with .predict(load, renewable, price, soc) as policy(obs, env) -> action."""
    def policy(obs, env):
        s = env.raw_state()
        return agent.predict(load=s["load_kw"], renewable=s["renewable_kw"], price=s["price"], soc=s["soc"])
    return policy


def price_thresholds(splits: Splits, low_q: float, high_q: float) -> tuple[float, float]:
    """Low / high price thresholds from percentiles of the training years' billed price."""
    prices = splits.train.columns[PRICE_CURRENT]
    return float(np.quantile(prices, low_q)), float(np.quantile(prices, high_q))


def tune_rule_based(agent_class, splits: Splits, action_mode: str, pairs=QUANTILE_PAIRS,
                    agent_kwargs: dict | None = None, **env_kwargs) -> pd.DataFrame:
    """Score every (low, high) percentile pair on the validation year. Best (lowest cost) row first."""
    val_env = make_envs(splits, action_mode=action_mode, **env_kwargs)["val"]
    rows = []
    for low_q, high_q in pairs:
        low, high = price_thresholds(splits, low_q, high_q)
        agent = agent_class(low_price=low, high_price=high, **(agent_kwargs or {}))
        summary = evaluate(val_env, as_policy(agent), with_baseline=False).summary
        rows.append({"low_percentile": low_q, "high_percentile": high_q, "low_price": low,
                     "high_price": high, "cost": summary["cost"],
                     "grid_import_kwh": summary["grid_import_kwh"]})
    return pd.DataFrame(rows).sort_values("cost").reset_index(drop=True)


def rule_based_factory(agent_class, low_price: float, high_price: float, **agent_kwargs):
    """A policy_factory(seed) for harness.run_baseline."""
    return lambda seed: as_policy(agent_class(low_price=low_price, high_price=high_price, **agent_kwargs))
