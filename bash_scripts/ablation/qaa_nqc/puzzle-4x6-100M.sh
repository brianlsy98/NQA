#!/usr/bin/env bash
# Q-adjoint policy/critic ablation on the puzzle-4x6 100M dataset.
set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"
readonly dataset_dir="${OGBENCH_DIR}/data/puzzle-4x6-play-100m-v0"
readonly -a env_names=(
  puzzle-4x6-play-singletask-task1-v0
)
readonly run_group=qaa_nqc
readonly -a seeds=(0 1 2 3)
readonly -a arms=(qam_dqc qam_nqc qaa_dqc nqa)
readonly discount=0.995
readonly horizon_length=5

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    for arm in "${arms[@]}"; do
      arm_args=()
      case "${arm}" in
        qam_dqc)
          agent_path=agents/ablation/qam_dqc.py
          arm_args+=(
            --agent.inv_temp=0.03
            --agent.num_qs=2
            --agent.q_agg=mean
            --agent.kappa_b=0.7
            --agent.kappa_d=0.5
            --agent.use_chunk_critic=True
            --agent.policy_execution_horizon=3
          )
          ;;
        qam_nqc)
          agent_path=agents/ablation/qam_nqc.py
          arm_args+=(
            --agent.inv_temp=0.03
            --agent.num_qs=2
            --agent.num_zs=2
            --agent.expectile=0.9
            --agent.policy_execution_horizon=3
          )
          ;;
        qaa_dqc)
          agent_path=agents/ablation/qaa_dqc.py
          arm_args+=(
            --agent.inv_temp=0.03
            --agent.num_qs=2
            --agent.q_agg=mean
            --agent.kappa_b=0.7
            --agent.kappa_d=0.5
            --agent.use_chunk_critic=True
            --agent.policy_execution_horizon=3
            --agent.tr_bound=1
          )
          ;;
        nqa)
          agent_path=agents/nqa.py
          arm_args+=(
            --agent.inv_temp=0.03
            --agent.tr_bound=1
            --agent.expectile=0.9
            --agent.policy_execution_horizon=3
          )
          ;;
        *) echo "Unknown arm: ${arm}" >&2; exit 1 ;;
      esac

      echo "--- ${env_name} | ${arm} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags="ablation,ablation2,qaa_nqc,${arm}" \
        --seed="${seed}" \
        --env_name="${env_name}" \
        --ogbench_dataset_dir="${dataset_dir}" \
        --agent="${agent_path}" \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}" \
        "${arm_args[@]}" \
        "$@"
    done
  done
done
