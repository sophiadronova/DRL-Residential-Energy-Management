
import pandas as pd

from agents.rule_based_cont import RuleBasedContinuous
from agents.rule_based_disc import RuleBasedDiscrete
from energy_env import EnergyData, make_env
from energy_env.constants import DEFAULT_DATA_PATH, COLUMN_MAP, DISCRETE, CONTINUOUS, PRICE_CURRENT
from energy_env.data import split_data
from evaluation.evaluate import compare_agents, print_comparison


def tune_price_thresholds(train_df, env_factory, agent_class):
    price_col = COLUMN_MAP[PRICE_CURRENT]

    low_percentiles = [0.10, 0.15, 0.20, 0.25, 0.30]
    high_percentiles = [0.90, 0.85, 0.80, 0.75, 0.70]

    results = []

    for low_q, high_q in zip(low_percentiles, high_percentiles):
        low_price = train_df[price_col].quantile(low_q)
        high_price = train_df[price_col].quantile(high_q)

        agent = agent_class(
            low_price=low_price,
            high_price=high_price,
        )

        evaluation = compare_agents(
            env_factory=env_factory,
            agents={"Rule-Based": agent},
            num_episodes=1,
        )

        results.append({
            "low_percentile": low_q,
            "high_percentile": high_q,
            "low_price": low_price,
            "high_price": high_price,
            "cost": evaluation["cost"].iloc[0],
            "grid_import_kwh": evaluation["grid_import_kwh"].iloc[0],
        })

    return pd.DataFrame(results).sort_values("cost").reset_index(drop=True)


def main():
    # Load and split dataset
    df = pd.read_csv(DEFAULT_DATA_PATH)
    train_df, val_df, test_df = split_data(df)

    # Create validation data object
    val_data = EnergyData.from_gb_household(val_df)

    # Environment factories
    def make_discrete_env():
        return make_env(
            data=val_data,
            action_mode=DISCRETE,
            episode_len=None,
            random_start=False,
        )

    def make_continuous_env():
        return make_env(
            data=val_data,
            action_mode=CONTINUOUS,
            episode_len=None,
            random_start=False,
        )

    # Tune discrete baseline
    print("\nTuning Discrete Rule-Based Baseline")

    discrete_tuning = tune_price_thresholds(
        train_df=train_df,
        env_factory=make_discrete_env,
        agent_class=RuleBasedDiscrete,
    )

    print(discrete_tuning.head(5).to_string(index=False))

    # Tune continuous baseline
    print("\nTuning Continuous Rule-Based Baseline")

    continuous_tuning = tune_price_thresholds(
        train_df=train_df,
        env_factory=make_continuous_env,
        agent_class=RuleBasedContinuous,
    )

    print(continuous_tuning.head(5).to_string(index=False))

    ############################################################
    # Select best thresholds for each baseline
    best_discrete = discrete_tuning.iloc[0]
    best_continuous = continuous_tuning.iloc[0]

    # Evaluate discrete baseline and no-battery baseline
    discrete_agents = {
        "No Battery": None,
        "Rule-Based Discrete": RuleBasedDiscrete(
            low_price=best_discrete["low_price"],
            high_price=best_discrete["high_price"],
        ),
    }

    discrete_results = compare_agents(
        env_factory=make_discrete_env,
        agents=discrete_agents,
        num_episodes=1,
    )

    # Evaluate continuous baseline
    continuous_agents = {
        "Rule-Based Continuous": RuleBasedContinuous(
            low_price=best_continuous["low_price"],
            high_price=best_continuous["high_price"],
            max_power_kw=2.5,
        ),
    }

    continuous_results = compare_agents(
        env_factory=make_continuous_env,
        agents=continuous_agents,
        num_episodes=1,
    )

    # Combine results
    results = pd.concat(
        [discrete_results, continuous_results],
        ignore_index=True,
    )

    print("\nSelected Price Thresholds")
    print(
        f"Rule-Based Discrete: "
        f"{best_discrete['low_percentile']:.0%} / "
        f"{best_discrete['high_percentile']:.0%}"
    )
    print(
        f"Rule-Based Continuous: "
        f"{best_continuous['low_percentile']:.0%} / "
        f"{best_continuous['high_percentile']:.0%}"
    )

    print("\nFinal Validation Comparison")
    print_comparison(results)


if __name__ == "__main__":
    main()
