#!/usr/bin/env bash

set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"
readonly dataset_dir="${OGBENCH_DIR}/data/puzzle-4x6-play-100m-v0"

readonly env_name=puzzle-4x6-play-singletask-task1-v0
readonly -a seeds=(0 1 2 3)
readonly -a methods=(qam_dqc qam_nqc qaa_dqc nqa)
readonly inv_temp=0.03
readonly tr_bound=1
readonly expectile=0.9
readonly kappa_b=0.7
readonly kappa_d=0.5
readonly best_of_n=32
readonly action_horizon_length=3
readonly discount=0.999
readonly horizon_length=5

for seed in "${seeds[@]}"; do
  for method in "${methods[@]}"; do
    case "${method}" in
      qam_dqc)
        method_args=(
          --agent=agents/ablation/qam_dqc.py
          --agent.inv_temp="${inv_temp}"
          --agent.num_qs=2
          --agent.q_agg=mean
          --agent.kappa_b="${kappa_b}"
          --agent.kappa_d="${kappa_d}"
          --agent.use_chunk_critic=True
          --agent.best_of_n="${best_of_n}"
          --agent.policy_chunk_size="${action_horizon_length}"
        )
        ;;
      qam_nqc)
        method_args=(
          --agent=agents/ablation/qam_nqc.py
          --agent.inv_temp="${inv_temp}"
          --agent.num_qs=2
          --agent.num_zs=2
          --agent.best_of_n="${best_of_n}"
          --agent.expectile="${expectile}"
          --agent.action_horizon_length="${action_horizon_length}"
        )
        ;;
      qaa_dqc)
        method_args=(
          --agent=agents/ablation/qaa_dqc.py
          --agent.inv_temp="${inv_temp}"
          --agent.tr_bound="${tr_bound}"
          --agent.num_qs=2
          --agent.q_agg=mean
          --agent.kappa_b="${kappa_b}"
          --agent.kappa_d="${kappa_d}"
          --agent.use_chunk_critic=True
          --agent.policy_chunk_size="${action_horizon_length}"
        )
        ;;
      nqa)
        method_args=(
          --agent=agents/nqa.py
          --agent.inv_temp="${inv_temp}"
          --agent.tr_bound="${tr_bound}"
          --agent.expectile="${expectile}"
          --agent.action_horizon_length="${action_horizon_length}"
        )
        ;;
    esac

    echo "--- ${env_name} | ${method} | seed=${seed} ---"
    python main.py \
      --run_group="${method}" \
      --tags=ablation2 \
      --seed="${seed}" \
      --env_name="${env_name}" \
      --ogbench_dataset_dir="${dataset_dir}" \
      "${method_args[@]}" \
      --agent.discount="${discount}" \
      --horizon_length="${horizon_length}"
  done
done
