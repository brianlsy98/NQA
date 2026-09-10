#!/usr/bin/env bash

set -euo pipefail

readonly -a env_names=(
  pointmaze-medium-navigate-singletask-task1-v0
)
readonly run_group=qam_vs_qamf
readonly -a seeds=(0)
readonly -a horizon_lengths=(1 5 25)
readonly -a variants=(qam qamf)
readonly inv_temp=0.1
readonly discount=0.995

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    for horizon_length in "${horizon_lengths[@]}"; do
      for variant in "${variants[@]}"; do
        case "${variant}" in
          qam)  fql_alpha=0 ;;
          qamf) fql_alpha=30 ;;
        esac

        echo "--- ${env_name} | ${variant} | H=${horizon_length} seed=${seed} ---"
        python main.py \
          --run_group="${run_group}" \
          --tags="obs,${variant}" \
          --seed="${seed}" \
          --env_name="${env_name}" \
          --agent=agents/qam.py \
          --agent.discount="${discount}" \
          --agent.inv_temp="${inv_temp}" \
          --agent.fql_alpha="${fql_alpha}" \
          --agent.num_qs=2 \
          --agent.batch_size=24576 \
          --ogbench_dataset_dir=bash_scripts/observation/data \
          --dataset_replace_interval=100000000 \
          --horizon_length="${horizon_length}"
      done
    done
  done
done
