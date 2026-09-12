#!/usr/bin/env bash

set -euo pipefail

readonly run_group=tune_qam
readonly -a seeds=(0)
readonly horizon_length=5

readonly -a env_names=(
  humanoidmaze-large-navigate-singletask-task1-v0
  humanoidmaze-medium-navigate-singletask-task1-v0
)

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    dataset_args=()
    case "${env_name}" in
      humanoidmaze-large-navigate-singletask-task1-v0)
        discount=0.999
        inv_temps=(0.3 1 0.1 3)
        ;;
      humanoidmaze-medium-navigate-singletask-task1-v0)
        discount=0.999
        inv_temps=(0.3 1 0.1 3)
        ;;
    esac
    for inv_temp in "${inv_temps[@]}"; do
      echo "--- ${env_name} | qam | inv_temp=${inv_temp} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=tune \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${dataset_args[@]}" \
        --agent=agents/qam.py \
        --agent.inv_temp="${inv_temp}" \
        --agent.fql_alpha=0 \
        --agent.edit_scale=0 \
        --agent.num_qs=2 \
        --agent.best_of_n=32 \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}"
    done
  done
done
