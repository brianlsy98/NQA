#!/usr/bin/env bash

set -euo pipefail

readonly env_name=puzzle-4x4-play-singletask-task4-v0
readonly run_group=nqa_kappa
readonly -a seeds=(0 1 2 3)
readonly -a expectiles=(0.5 0.7 0.9 0.95 0.99)
readonly policy_execution_horizon=3
readonly inv_temp=0.1
readonly tr_bound=1
readonly discount=0.995
readonly horizon_length=5

for seed in "${seeds[@]}"; do
  for expectile in "${expectiles[@]}"; do
    echo "--- ${env_name} | NQA | seed=${seed} expectile=${expectile} ---"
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
