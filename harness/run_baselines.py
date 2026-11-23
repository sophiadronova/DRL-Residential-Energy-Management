# import tempfile
from pathlib import Path

import pandas as pd

from agents.rule_based_cont import RuleBasedContinuous
from agents.rule_based_disc import RuleBasedDiscrete
from energy_env import BatteryConfig

from . import (Protocol, aggregate, idle_policy, load_splits, load_summaries, make_random_policy,
               price_thresholds, rule_based_factory, run_baseline, tune_rule_based)

from energy_env.constants import (DISCRETE, CONTINUOUS,
                                  RULE_BASED_DISCRETE, RULE_BASED_CONTINUOUS,
                                  IDLE, RANDOM,
                                  SHARED_PATH, BASELINES_PATH)

from dataclasses import replace
from .config import load_configs


def main(proto=None, baseline_config=None):
    pd.set_option("display.width", 200)

    if proto is None or baseline_config is None:
        proto, baseline_config = load_configs(
            SHARED_PATH,
            BASELINES_PATH,
        )

    splits = load_splits(proto.data_path, proto.data_config())

    results_dir = Path(proto.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    run_baseline(
        "idle",
        lambda seed: idle_policy,
        replace(
            proto,
            seeds=tuple(baseline_config["idle"]["seeds"]),
            action_mode=DISCRETE,
        ),
        splits=splits,
    )

    run_baseline(
        "random",
        make_random_policy,
        replace(
            proto,
            seeds=tuple(baseline_config["random"]["seeds"]),
            action_mode=DISCRETE,
        ),
        splits=splits,
    )

    battery = proto.battery or BatteryConfig()

    env_kwargs = dict(proto.env_kwargs)
    env_kwargs["battery"] = battery

    for name, mode, agent_class, kwargs in (
        (RULE_BASED_DISCRETE, DISCRETE, RuleBasedDiscrete, {}),
        (RULE_BASED_CONTINUOUS, CONTINUOUS, RuleBasedContinuous,
            {"max_power_kw": battery.max_power_kw}),
    ):
        settings = baseline_config[name]
        agent_proto = replace(proto, action_mode=mode, seeds=tuple(settings["seeds"]))

        if settings.get("tune_thresholds", True):
            tuning = tune_rule_based(agent_class, splits, mode, 
                                     train_episode_len=proto.train_episode_len, 
                                     agent_kwargs=kwargs, **env_kwargs,)

            best = tuning.iloc[0]
            low_q = best["low_percentile"]
            high_q = best["high_percentile"]

            print(
                f"{name}: best percentiles "
                f"{low_q:.0%}/{high_q:.0%} "
                f"(low {best['low_price']:.4f}, "
                f"high {best['high_price']:.4f})"
            )
        else:
            raise ValueError(f"{name}: fixed thresholds are not configured yet")

        low, high = price_thresholds(splits, low_q, high_q)
        rule_based_fac = rule_based_factory(agent_class, low, high, **kwargs)
        run_baseline(name, rule_based_fac, agent_proto, splits=splits,)

    # print(aggregate(load_summaries(results_dir)).round(3).to_string(index=False))
    baseline_algos = {
        IDLE,
        RANDOM,
        RULE_BASED_DISCRETE,
        RULE_BASED_CONTINUOUS,
    }

    results = aggregate(load_summaries(results_dir))

    results = (
        results[results["algo"].isin(baseline_algos)]
        .sort_values("run_id")
        .drop_duplicates(subset=["algo", "split"], keep="last")
    )

    print(results.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
