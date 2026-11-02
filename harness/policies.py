"""Reference policies."""
from __future__ import annotations

import numpy as np

from energy_env import ACTION_IDLE


def idle_policy(obs, env):
    """Never touch the battery, 'no battery' reference used for savings %."""
    if env.cfg.action_mode == "discrete":
        return ACTION_IDLE
    return np.zeros(1, dtype=np.float32)


def make_random_policy(seed: int = 0):
    """Uniformly random actions"""
    rng = np.random.default_rng(seed)

    def policy(obs, env):
        if env.cfg.action_mode == "discrete":
            return int(rng.integers(0, 3))
        return rng.uniform(-1.0, 1.0, size=1).astype(np.float32)

    return policy
