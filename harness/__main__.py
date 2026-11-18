"""Command-line entry point for experiments."""

import argparse

from .run_baselines import main as run_baselines
from .run_dqn import main as run_dqn
from .run_ddqn import main as run_ddqn
from energy_env.constants import BASELINES, DQN, DDQN, PPO, SAC, ALGORITHMS



def main():
    parser = argparse.ArgumentParser(
        description="Residential Energy Management RL Experiments"
    )

    parser.add_argument(
        "algorithm",
        choices=ALGORITHMS,
        help="Algorithm or experiment to run",
    )

    args = parser.parse_args()

    if args.algorithm == BASELINES:
        run_baselines()
    elif args.algorithm == DQN:
        run_dqn()
    elif args.algorithm == DDQN:
        run_ddqn()
    else:
        raise NotImplementedError(
            f"{args.algorithm.upper()} training is not implemented yet."
        )


if __name__ == "__main__":
    main()