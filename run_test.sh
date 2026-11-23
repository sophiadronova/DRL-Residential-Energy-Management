#!/usr/bin/env bash
set -euo pipefail

DQN_RUN_ID="20261121_143817_979966"
DDQN_RUN_ID="20261123_145515_145540"
PPO_RUN_ID="20261118_195357_555508"
SAC_RUN_ID="20261121_150448_683914"


python -m harness.test \
    --run-id "dqn=${DQN_RUN_ID}" \
    --run-id "ddqn=${DDQN_RUN_ID}" \
    --run-id "ppo=${PPO_RUN_ID}" \
    --run-id "sac=${SAC_RUN_ID}"