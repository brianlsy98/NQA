#!/usr/bin/env bash

set -euo pipefail

readonly env_name=antmaze-giant-navigate-singletask-task1-v0
readonly run_group=nqa_actionh
readonly -a seeds=(0 1 2 3)
readonly -a action_horizon_lengths=(1 2 3 4 5)
readonly inv_temp=3
readonly tr_bound=-1
readonly expectile=0.9
readonly discount=0.995
readonly horizon_length=5

for seed in "${seeds[@]}"; do
  for action_horizon_length in "${action_horizon_lengths[@]}"; do
    echo "--- ${env_name} | NQA | seed=${seed} action_horizon_length=${action_horizon_length} ---"
    python main.py \
      --run_group="${run_group}" \
      --tags=ablation \
      --seed="${seed}" \
      --env_name="${env_name}" \
      --agent=agents/nqa.py \
      --agent.action_horizon_length="${action_horizon_length}" \
      --agent.inv_temp="${inv_temp}" \
      --agent.tr_bound="${tr_bound}" \
      --agent.expectile="${expectile}" \
      --agent.discount="${discount}" \
      --horizon_length="${horizon_length}"
  done
done
