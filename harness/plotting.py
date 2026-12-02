
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from .results import load_summaries



def plot_training_loss(steps, losses, save_path, algo="DQN"):
    """Plot training loss and its moving average."""
    # log scale cannot display zero or negative values so we can filter them
    loss_series = pd.Series(losses, dtype=float)
    loss_series = loss_series.where(loss_series > 0)
    smoothed = loss_series.rolling(
        window=200,
        min_periods=1,
    ).mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(steps, loss_series, alpha=0.2, label="TD Loss")
    ax.plot(steps, smoothed, linewidth=2, label="Moving Average (200 updates)")

    ax.set_yscale("log")
    ax.set_xlim(left=5000) # focus training after the initial large loss spike

    ax.set_xlabel("Training Steps")
    ax.set_ylabel("TD Loss")
    ax.set_title(f"{algo.upper()} Training Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_training_rewards(steps, rewards, save_path, algo="DQN"):
    """Plot episode rewards and their moving average."""
    smoothed = pd.Series(rewards).rolling(
        window=50,
        min_periods=1,
    ).mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(steps, rewards, alpha=0.2, label="Episode Reward")
    ax.plot(
        steps,
        smoothed,
        linewidth=2,
        label="Moving Average (50 episodes)",
    )

    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Episode Reward")
    ax.set_title(f"{algo.upper()} Training Rewards")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)


def plot_validation_cost(steps, costs, save_path, algo="DQN", baseline_cost=None, baseline_name=None):
    """Plot validation cost across training checkpoints."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(steps, costs, marker="o", label=algo.upper())

    if baseline_cost is not None:
        ax.axhline(
            baseline_cost,
            linestyle="--",
            label=baseline_name or "Baseline",
        )

    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Validation Cost")
    ax.set_title(f"{algo.upper()} Validation Performance")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)



def plot_sac_losses(steps, q1_losses, q2_losses, actor_losses, save_path):
    """Plot SAC critic and actor training losses."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    q1_smoothed = pd.Series(q1_losses).rolling(
        window=200, min_periods=1
    ).mean()

    q2_smoothed = pd.Series(q2_losses).rolling(
        window=200, min_periods=1
    ).mean()

    actor_smoothed = pd.Series(actor_losses).rolling(
        window=200, min_periods=1
    ).mean()

    axes[0].plot(steps, q1_losses, alpha=0.15, label="Q1 Loss")
    axes[0].plot(steps, q2_losses, alpha=0.15, label="Q2 Loss")
    axes[0].plot(steps, q1_smoothed, linewidth=2, label="Q1 Moving Average")
    axes[0].plot(steps, q2_smoothed, linewidth=2, label="Q2 Moving Average")

    axes[0].set_xlabel("Training Steps")
    axes[0].set_ylabel("Critic Loss")
    axes[0].set_title("SAC Critic Losses")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].plot(steps, actor_losses, alpha=0.2, label="Actor Loss")
    axes[1].plot(
        steps, actor_smoothed,
        linewidth=2,
        label="Moving Average (200 updates)",
    )

    axes[1].set_xlabel("Training Steps")
    axes[1].set_ylabel("Actor Loss")
    axes[1].set_title("SAC Actor Loss")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


########################################################################
######################## TEST PLOTS ####################################
########################################################################
PLOT_ORDER = (
    "idle", "random", "rule_based_discrete", "rule_based_continuous",
    "dqn", "ddqn", "ppo", "sac",
)


def load_validation_results(results_dir, selected_runs, baseline_names):
    """Read saved validation evaluations, never retrain or retune policies."""
    root = Path(results_dir)
    frames = []

    for algo in (*baseline_names, *selected_runs):
        # For learned agents, use the exact run whose checkpoint was tested.
        # For reference policies, use their most recently saved validation run.
        folder = root / algo
        if algo in selected_runs:
            folder = folder / selected_runs[algo]

        data = load_summaries(folder)
        data = data[(data["algo"] == algo) & (data["split"] == "val")].copy()
        if data.empty:
            raise ValueError(f"No saved validation results found for {algo} in {folder}")

        if algo not in selected_runs:
            latest_run_id = data["run_id"].max()
            data = data[data["run_id"] == latest_run_id]
        frames.append(data)

    return pd.concat(frames, ignore_index=True)


def _summary(df):
    return df.groupby("algo").agg(
        cost_mean=("cost", "mean"),
        cost_std=("cost", "std"),
        savings_mean=("savings_pct", "mean"),
        savings_std=("savings_pct", "std"),
        cycles_mean=("battery_cycles", "mean"),
        cycles_std=("battery_cycles", "std"),
    )


def _order(*frames):
    found = set().union(*(set(frame.index) for frame in frames))
    return [algo for algo in PLOT_ORDER if algo in found]


def plot_test_cost(test_results, output_dir):
    test = _summary(test_results)
    labels = _order(test)
    x = np.arange(len(labels))
    means = test.loc[labels, "cost_mean"].to_numpy()
    std = test.loc[labels, "cost_std"].fillna(0).to_numpy()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x, means, yerr=std, capsize=4)
    ax.set_xticks(x, [name.replace("_", "\n") for name in labels])
    ax.set_ylabel("Annual electricity cost (GBP)")
    ax.set_title("2019 test: electricity cost by policy")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_dir / "test_cost_comparison.png", dpi=180)
    plt.close(fig)


def plot_validation_vs_test_savings(validation_results, test_results, output_dir):
    val = _summary(validation_results)
    test = _summary(test_results)
    labels = [algo for algo in _order(val, test) if algo in val.index and algo in test.index]
    x = np.arange(len(labels))
    width = 0.38

    val_mean = val.loc[labels, "savings_mean"].to_numpy()
    val_std = val.loc[labels, "savings_std"].fillna(0).to_numpy()
    test_mean = test.loc[labels, "savings_mean"].to_numpy()
    test_std = test.loc[labels, "savings_std"].fillna(0).to_numpy()

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - width / 2, val_mean, width, yerr=val_std, capsize=3, label="Validation (2018)")
    ax.bar(x + width / 2, test_mean, width, yerr=test_std, capsize=3, label="Test (2019)")
    ax.axhline(0, linewidth=0.8)
    ax.set_xticks(x, [name.replace("_", "\n") for name in labels])
    ax.set_ylabel("Savings relative to idle (%)")
    ax.set_title("Validation vs. test: relative electricity savings")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(output_dir / "validation_vs_test_savings.png", dpi=180)
    plt.close(fig)


def plot_cost_vs_battery_cycles(test_results, output_dir):
    test = _summary(test_results)
    labels = _order(test)

    fig, ax = plt.subplots(figsize=(9, 6))
    for algo in labels:
        row = test.loc[algo]
        ax.scatter(row["cycles_mean"], row["cost_mean"], s=75)
        ax.annotate(algo, (row["cycles_mean"], row["cost_mean"]),
                    xytext=(5, 5), textcoords="offset points", fontsize=9)

    ax.set_xlabel("Equivalent full battery cycles/year")
    ax.set_ylabel("Annual electricity cost (GBP)")
    ax.set_title("2019 test: electricity cost vs. battery cycling")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "cost_vs_battery_cycles.png", dpi=180)
    plt.close(fig)


def plot_test_results(test_results, validation_results, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_test_cost(test_results, output_dir)
    plot_validation_vs_test_savings(validation_results, test_results, output_dir)
    plot_cost_vs_battery_cycles(test_results, output_dir)
    print(f"Test figures saved to {output_dir}")


########################################################################
######################## DEGRADATION PLOTS ####################################
########################################################################

def plot_degradation_cycles(df, save_path):
    """Compare battery cycling across degradation coefficients."""
    fig, ax = plt.subplots(figsize=(8, 5))

    x = np.arange(len(df))
    labels = [f"{v:g}" for v in df["coefficient"]]

    ax.errorbar(
        x,
        df["cycles_mean"],
        yerr=df["cycles_std"],
        fmt="o-",
        capsize=4,
        linewidth=2,
        markersize=6,
    )

    ax.set_xlabel("Degradation Coefficient (GBP/kWh)")
    ax.set_ylabel("Equivalent Full Battery Cycles")
    ax.set_title("Battery Cycling vs. Degradation Penalty")
    ax.set_xticks(x, labels)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_degradation_electricity_cost(df, save_path):
    """Compare electricity costs across degradation coefficients."""
    fig, ax = plt.subplots(figsize=(8, 5))

    ax.errorbar(
        df["coefficient"],
        df["electricity_mean"],
        yerr=df["electricity_std"],
        fmt="o-",
        capsize=4,
        linewidth=2,
        markersize=6,
        label="SAC",
    )

    ax.set_xlabel("Degradation Coefficient (GBP/kWh)")
    ax.set_ylabel("Electricity Cost (GBP)")
    ax.set_title("Electricity Cost vs. Degradation Penalty")
    ax.set_xticks(df["coefficient"])
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_degradation_tradeoff(df, save_path):
    """Show electricity cost versus battery cycling for each coefficient."""
    fig, ax = plt.subplots(figsize=(8, 5))

    df = df.sort_values("cycles_mean")

    ax.plot(
        df["cycles_mean"],
        df["electricity_mean"],
        marker="o",
        linewidth=2,
        markersize=7,
    )

    for _, row in df.iterrows():
        ax.annotate(
            f"λ = {row['coefficient']:g}",
            (row["cycles_mean"], row["electricity_mean"]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=10,
        )

    ax.set_xlabel("Equivalent Full Battery Cycles")
    ax.set_ylabel("Electricity Cost (GBP)")
    ax.set_title("Electricity Cost vs. Battery Cycling")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)

########################################################################
######################## GRID EXPORT PLOTS ####################################
########################################################################

def plot_export_cost(comparison, save_path):
    """Compare SAC net electricity costs with idle-battery baselines."""
    import matplotlib.pyplot as plt
    import numpy as np

    df = comparison.sort_values("allow_export")
    labels = ["No Export", "Export"]
    x = np.arange(len(df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        x - width / 2,
        df["cost_mean"],
        width,
        yerr=df["cost_std"],
        capsize=5,
        label="SAC",
    )

    ax.bar(
        x + width / 2,
        df["idle_cost_mean"],
        width,
        label="Idle Battery",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Net Electricity Cost (£)")
    ax.set_title("Grid Export: Net Electricity Cost")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_export_cycles(comparison, save_path):
    """Compare battery cycling with and without grid export."""
    import matplotlib.pyplot as plt
    import numpy as np

    df = comparison.sort_values("allow_export")
    labels = ["No Export", "Export"]
    x = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        x,
        df["battery_cycles_mean"],
        yerr=df["battery_cycles_std"],
        capsize=5,
        width=0.5,
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Equivalent Battery Cycles")
    ax.set_title("Grid Export: Battery Cycling")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)


def plot_export_energy(comparison, save_path):
    """Compare grid exports and renewable curtailment."""
    import matplotlib.pyplot as plt
    import numpy as np

    df = comparison.sort_values("allow_export")
    labels = ["No Export", "Export"]
    x = np.arange(len(df))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))

    ax.bar(
        x - width / 2,
        df["grid_export_kwh_mean"],
        width,
        yerr=df["grid_export_kwh_std"],
        capsize=5,
        label="Grid Export",
    )

    ax.bar(
        x + width / 2,
        df["curtailed_kwh_mean"],
        width,
        yerr=df["curtailed_kwh_std"],
        capsize=5,
        label="Renewable Curtailment",
    )

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Energy (kWh)")
    ax.set_title("Grid Export: Renewable Energy Management")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
