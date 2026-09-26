#!/usr/bin/env bash

set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"
readonly dataset_dir="${OGBENCH_DIR}/data/humanoidmaze-giant-navigate-100m-v0"

readonly run_group=nqa_hmg
readonly -a seeds=(0 1 2 3)
readonly -a env_names=(
  humanoidmaze-giant-navigate-singletask-task1-v0
  humanoidmaze-giant-navigate-singletask-task2-v0
  humanoidmaze-giant-navigate-singletask-task3-v0
  humanoidmaze-giant-navigate-singletask-task4-v0
  humanoidmaze-giant-navigate-singletask-task5-v0
)
readonly -a horizon_lengths=(5 10 15 20 25)
readonly policy_execution_horizon=1
readonly inv_temp=1.0
readonly tr_bound=3
readonly expectile=0.9
readonly discount=0.999

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    for horizon_length in "${horizon_lengths[@]}"; do
      echo "--- ${env_name} | NQA | seed=${seed} H=${horizon_length} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=hmg \
        --seed="${seed}" \
        --env_name="${env_name}" \
        --ogbench_dataset_dir="${dataset_dir}" \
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
