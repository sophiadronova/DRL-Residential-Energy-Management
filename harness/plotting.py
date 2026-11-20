
import matplotlib.pyplot as plt
import pandas as pd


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
