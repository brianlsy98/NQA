#!/usr/bin/env bash

set -euo pipefail

readonly env_name=humanoidmaze-large-navigate-singletask-task1-v0
readonly run_group=nqa_sensitivity
readonly -a seeds=(0 1 2 3)
readonly -a inv_temps=(3 1 0.3 0.1 0.03)
readonly -a tr_bounds=(0.1 0.3 1.0 3.0 -1)
readonly policy_execution_horizon=1
readonly expectile=0.9
readonly discount=0.999
readonly horizon_length=5

for seed in "${seeds[@]}"; do
  for inv_temp in "${inv_temps[@]}"; do
    for tr_bound in "${tr_bounds[@]}"; do
      echo "--- ${env_name} | NQA | seed=${seed} inv_temp=${inv_temp} tr_bound=${tr_bound} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=sensitivity \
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
done
