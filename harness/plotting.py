import matplotlib.pyplot as plt
import pandas as pd


def plot_training_loss(steps, losses, save_path):
    """Plot DQN TD loss and its moving average."""
    smoothed = pd.Series(losses).rolling(
        window=200,
        min_periods=1,
    ).mean()

    fig, ax = plt.subplots(figsize=(10, 5))

    # log scale cannot display zero or negative values so we can filter them
    loss_series = pd.Series(losses, dtype=float)
    loss_series = loss_series.where(loss_series > 0)
    smoothed = loss_series.rolling(
        window=200,
        min_periods=1,
    ).mean()

    ax.plot(steps, loss_series, alpha=0.2, label="TD Loss")
    ax.plot(steps, smoothed, linewidth=2, label="Moving Average (200 updates)")

    ax.set_yscale("log")
    ax.set_xlim(left=5000) # focus training after the initial large loss spike

    ax.set_xlabel("Training Steps")
    ax.set_ylabel("TD Loss")
    ax.set_title("DQN Training Loss")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def plot_validation_cost(steps, costs, idle_cost, save_path):
    """Plot validation electricity cost over training steps."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(
        steps,
        costs,
        marker="o",
        label="DQN Validation Cost",
    )

    ax.axhline(
        idle_cost,
        color="gray",
        linestyle="--",
        label="Idle Baseline",
    )

    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Validation Electricity Cost")
    ax.set_title("DQN Validation Learning Curve")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)

def plot_training_rewards(steps, rewards, save_path):
    """Plot DQN episode rewards and their moving average."""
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
    ax.set_title("DQN Training Rewards")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)

def plot_validation_cost(steps, costs, save_path):
    """Plot DQN validation cost across training checkpoints."""
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.plot(steps, costs, marker="o", label="DQN")
    ax.axhline(
        69.44,
        linestyle="--",
        label="Rule-Based Discrete",
    )

    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Validation Cost")
    ax.set_title("DQN Validation Performance")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    fig.savefig(save_path)
    plt.close(fig)