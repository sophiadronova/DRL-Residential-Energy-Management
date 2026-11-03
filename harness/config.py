import json
from pathlib import Path

from energy_env import BatteryConfig
from .runner import Protocol


def load_configs(
    shared_path: str | Path,
    algorithm_path: str | Path,
) -> tuple[Protocol, dict]:

    with open(shared_path) as f:
        shared = json.load(f)

    with open(algorithm_path) as f:
        algorithm = json.load(f)

    if shared.get("battery") is not None:
        shared["battery"] = BatteryConfig(**shared["battery"])

    for key in ("seeds", "eval_splits", "renewable_sources", "optional_obs"):
        if key in shared:
            shared[key] = tuple(shared[key])

    protocol = Protocol(**shared)

    return protocol, algorithm