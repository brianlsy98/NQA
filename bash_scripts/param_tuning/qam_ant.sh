#!/usr/bin/env bash

set -euo pipefail

readonly run_group=tune_qam
readonly -a seeds=(1)
readonly horizon_length=5

readonly -a env_names=(
  # antmaze-large-navigate-singletask-task1-v0
  # antmaze-large-navigate-singletask-task2-v0
  # antmaze-large-navigate-singletask-task3-v0
  # antmaze-large-navigate-singletask-task4-v0
  # antmaze-large-navigate-singletask-task5-v0
  # antmaze-giant-navigate-singletask-task1-v0
  # antmaze-giant-navigate-singletask-task2-v0
  # antmaze-giant-navigate-singletask-task3-v0
  antmaze-giant-navigate-singletask-task4-v0
  antmaze-giant-navigate-singletask-task5-v0
)

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    # QAM tau values from etc/latex/param_detail.tex.
    case "${env_name}" in
      antmaze-large-*) inv_temp=1 ;;
      antmaze-giant-*) inv_temp=0.3 ;;
    esac
    echo "--- ${env_name} | qam | inv_temp=${inv_temp} | seed=${seed} ---"
    python main.py \
      --run_group="${run_group}" \
      --tags=tune \
      --seed="${seed}" \
      --env_name="${env_name}" \
      --agent=agents/qam.py \
      --agent.inv_temp="${inv_temp}" \
      --agent.fql_alpha=0 \
      --agent.edit_scale=0 \
      --agent.num_qs=2 \
      --agent.best_of_n=32 \
      --agent.discount=0.995 \
      --horizon_length="${horizon_length}"
  done
done
