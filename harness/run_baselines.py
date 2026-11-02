# import tempfile
from pathlib import Path

import pandas as pd

from agents.rule_based_cont import RuleBasedContinuous
from agents.rule_based_disc import RuleBasedDiscrete
from energy_env import BatteryConfig

from . import (Protocol, aggregate, idle_policy, load_splits, load_summaries, make_random_policy,
               price_thresholds, rule_based_factory, run_baseline, tune_rule_based)

from energy_env.constants import DISCRETE, CONTINUOUS, RULE_BASED_DISCRETE, RULE_BASED_CONTINUOUS


def main() -> None:
    pd.set_option("display.width", 200)
    proto = Protocol()
    splits = load_splits(proto.data_path, proto.data_config())
    # with tempfile.TemporaryDirectory() as tmp:
    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    one = dict(seeds=(0,), results_dir=str(results_dir))
    run_baseline("idle", lambda seed: idle_policy, Protocol(**one), splits=splits)
    run_baseline("random", make_random_policy, Protocol(seeds=(0, 1, 2), results_dir=str(results_dir)), splits=splits)

    for name, mode, agent_class, kwargs in (
        (RULE_BASED_DISCRETE, DISCRETE, RuleBasedDiscrete, {}),
        (RULE_BASED_CONTINUOUS, CONTINUOUS, RuleBasedContinuous,
            {"max_power_kw": BatteryConfig().max_power_kw}),
    ):
        tuning = tune_rule_based(agent_class, splits, mode, agent_kwargs=kwargs)
        best = tuning.iloc[0]
        print(f"{name}: best percentiles {best['low_percentile']:.0%}/{best['high_percentile']:.0%} "
                f"(low {best['low_price']:.4f}, high {best['high_price']:.4f})")
        low, high = price_thresholds(splits, best["low_percentile"], best["high_percentile"])
        run_baseline(name, rule_based_factory(agent_class, low, high, **kwargs),
                        Protocol(action_mode=mode, **one), splits=splits)

    print(aggregate(load_summaries(results_dir)).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
