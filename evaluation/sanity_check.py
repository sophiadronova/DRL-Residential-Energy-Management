
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from agents.rule_based_disc import RuleBasedDiscrete
from agents.rule_based_cont import RuleBasedContinuous
from energy_env import EnergyData, make_env
from energy_env.constants import (
    DEFAULT_DATA_PATH,
    COLUMN_MAP,
    CONTINUOUS,
    DISCRETE,
    PRICE_CURRENT,
)
from energy_env.data import split_data


def run_sanity_check(env, agent, hours=24):
    obs, info = env.reset(seed=42)
    records = []

    for step in range(hours):
        state = env.raw_state()

        action = agent.predict(
            load=state["load_kw"],
            renewable=state["renewable_kw"],
            price=state["price"],
            soc=state["soc"],
        )

        obs, reward, terminated, truncated, info = env.step(action)
        # Check battery SoC limits
        assert 0.10 - 1e-6 <= env.soc <= 0.95 + 1e-6, (
            f"SoC out of bounds at step {step}: {env.soc}"
        )

        # Check grid imports
        assert info["grid_import_kwh"] >= -1e-6, (
            f"Negative grid import at step {step}"
        )

        # Check that exporting is disabled
        assert abs(info.get("grid_export_kwh", 0.0)) < 1e-6, (
            f"Unexpected grid export at step {step}"
        )

        # Check continuous action range
        if not np.isscalar(action):
            action_value = float(np.asarray(action).item())
            assert -1.0 - 1e-6 <= action_value <= 1.0 + 1e-6, (
                f"Continuous action out of bounds at step {step}"
            )

        records.append({
            "step": step,
            "load_kw": state["load_kw"],
            "renewable_kw": state["renewable_kw"],
            "price": state["price"],
            "soc": state["soc"],
            "action": (
                int(action)
                if np.isscalar(action)
                else float(np.asarray(action).item())
            ),
            "grid_import_kwh": info["grid_import_kwh"],
            "grid_export_kwh": info.get("grid_export_kwh", 0.0),
            "cost": info["cost"],
        })

        if terminated or truncated:
            break

    return pd.DataFrame(records)


def plot_sanity_check(df, title):
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    # Household demand and renewable generation
    axes[0].plot(df["step"], df["load_kw"], label="Load")
    axes[0].plot(df["step"], df["renewable_kw"], label="Renewable")
    axes[0].set_ylabel("Power (kW)")
    axes[0].legend()
    axes[0].grid(True)

    # Battery state of charge
    axes[1].plot(df["step"], df["soc"], label="Battery SoC")
    axes[1].axhline(0.10, linestyle="--", color="red")
    axes[1].axhline(0.95, linestyle="--", color="red")
    axes[1].set_ylabel("SoC")
    axes[1].legend()
    axes[1].grid(True)

    # Grid imports
    axes[2].bar(df["step"], df["grid_import_kwh"])
    axes[2].set_ylabel("Grid import (kWh)")
    axes[2].set_xlabel("Hour")
    axes[2].grid(True)

    fig.suptitle(title)
    plt.tight_layout()
    plt.show()


def main():
    df = pd.read_csv(DEFAULT_DATA_PATH)
    train_df, val_df, test_df = split_data(df)

    price_col = COLUMN_MAP[PRICE_CURRENT]

    # Best percentiles from validation tuning
    configurations = [
        ("Discrete", DISCRETE, RuleBasedDiscrete, 0.15, 0.85),
        ("Continuous", CONTINUOUS, RuleBasedContinuous, 0.30, 0.70),
    ]

    for name, action_mode, agent_class, low_q, high_q in configurations:
        low_price = train_df[price_col].quantile(low_q)
        high_price = train_df[price_col].quantile(high_q)

        agent = agent_class(
            low_price=low_price,
            high_price=high_price,
        )

        data = EnergyData.from_gb_household(val_df)

        env = make_env(
            data=data,
            action_mode=action_mode,
            episode_len=None,
            random_start=False,
        )

        results = run_sanity_check(env, agent, hours=8760)

        print(f"\n{name} Sanity Check")
        print(results.head(24).to_string(index=False))

        print(f"\nTotal grid cost: {results['cost'].sum():.4f}")
        print(f"Total grid imports: {results['grid_import_kwh'].sum():.4f} kWh")
        print(f"SoC range: {results['soc'].min():.3f} - {results['soc'].max():.3f}")

        plot_sanity_check(results, f"{name} Rule-Based Agent")

        env.close()


if __name__ == "__main__":
    main()
