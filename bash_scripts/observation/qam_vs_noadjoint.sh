#!/usr/bin/env bash

set -euo pipefail

readonly -a env_names=(
  pointmaze-medium-navigate-singletask-task1-v0
)
readonly run_group=qam_vs_noadjoint
readonly -a seeds=(0)
readonly -a arms=(qam noadjoint_same noadjoint_qgf noadjoint_mid)
readonly inv_temp=0.1
readonly discount=0.995
readonly horizon_length=5

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    for arm in "${arms[@]}"; do
      case "${arm}" in
        qam)
          arm_args=(
            --agent=agents/qam.py
          )
          ;;
        noadjoint_same)
          arm_args=(
            --agent=agents/ablation/qam_wo_adjoints.py
            --agent.q_grad_mode=same
          )
          ;;
        noadjoint_qgf)
          arm_args=(
            --agent=agents/ablation/qam_wo_adjoints.py
            --agent.q_grad_mode=qgf
          )
          ;;
        noadjoint_mid)
          arm_args=(
            --agent=agents/ablation/qam_wo_adjoints.py
            --agent.q_grad_mode=mid
          )
          ;;
      esac

      echo "--- ${env_name} | ${arm} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags="obs,${arm}" \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${arm_args[@]}" \
        --agent.discount="${discount}" \
        --agent.inv_temp="${inv_temp}" \
        --agent.fql_alpha=0 \
        --agent.num_qs=2 \
        --agent.batch_size=12288 \
        --ogbench_dataset_dir=bash_scripts/observation/data \
        --dataset_replace_interval=100000000 \
        --horizon_length="${horizon_length}"
    done
  done
done
