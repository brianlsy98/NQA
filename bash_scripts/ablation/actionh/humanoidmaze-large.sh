#!/usr/bin/env bash

set -euo pipefail

readonly env_name=humanoidmaze-large-navigate-singletask-task1-v0
readonly run_group=nqa_actionh
readonly -a seeds=(0 1 2 3)
readonly -a policy_execution_horizons=(1 2 3 4 5)
readonly inv_temp=1
readonly tr_bound=3
readonly expectile=0.9
readonly discount=0.999
readonly horizon_length=5

for seed in "${seeds[@]}"; do
  for policy_execution_horizon in "${policy_execution_horizons[@]}"; do
    echo "--- ${env_name} | NQA | seed=${seed} policy_execution_horizon=${policy_execution_horizon} ---"
    python main.py \
      --run_group="${run_group}" \
      --tags=ablation \
      --seed="${seed}" \
      --env_name="${env_name}" \
      --agent=agents/nqa.py \
      --agent.policy_execution_horizon="${policy_execution_horizon}" \
      --agent.inv_temp="${inv_temp}" \
      --agent.tr_bound="${tr_bound}" \
      --agent.expectile="${expectile}" \
      --agent.discount="${discount}" \
      --horizon_length="${horizon_length}"
  done
done
