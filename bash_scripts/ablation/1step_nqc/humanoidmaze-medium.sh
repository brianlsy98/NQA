#!/usr/bin/env bash
# One-step policies: expected-return/single-action critics vs. NQC.
set -euo pipefail

# NQA uses existing results and is not launched here. All launched methods
# draw directly from their one-step policies without candidate selection.
readonly -a env_names=(
  humanoidmaze-medium-navigate-singletask-task1-v0
)
readonly run_group=1step_nqc
readonly -a seeds=(0 1 2 3)
readonly -a arms=(qamf qamf_nqc fan fan_nqc qaa)
readonly discount=0.999
for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    for arm in "${arms[@]}"; do
      arm_args=()
      case "${arm}" in
        qamf)
          agent_path=agents/ablation/qamf.py
          arm_args+=(
            --horizon_length=1
            --agent.action_chunking=False
            --agent.flow_steps=10
            --agent.use_nqc=False
            --agent.policy_execution_horizon=1
            --agent.inv_temp=1
            --agent.fql_alpha=30
            --agent.num_qs=2
          )
          ;;
        qaa)
          agent_path=agents/ablation/qaa.py
          arm_args+=(
            --horizon_length=1
            --agent.action_chunking=False
            --agent.flow_steps=10
            --agent.inv_temp=1
            --agent.tr_bound=3
            --agent.num_qs=2
          )
          ;;
        fan)
          agent_path=agents/fan.py
          arm_args+=(
            --horizon_length=1
            --agent.action_chunking=False
            --agent.alpha1=10
            --agent.alpha2=0.1
            --agent.expectile=0.9
            --agent.num_qs=2
          )
          ;;
        qamf_nqc)
          agent_path=agents/ablation/qamf.py
          arm_args+=(
            --horizon_length=5
            --agent.action_chunking=True
            --agent.flow_steps=10
            --agent.use_nqc=True
            --agent.policy_execution_horizon=1
            --agent.inv_temp=1
            --agent.fql_alpha=30
            --agent.expectile=0.9
            --agent.num_zs=2
            --agent.num_qs=2
          )
          ;;
        fan_nqc)
          agent_path=agents/ablation/fan_nqc.py
          arm_args+=(
            --horizon_length=5
            --agent.action_chunking=True
            --agent.policy_execution_horizon=1
            --agent.alpha1=10
            --agent.alpha2=0.1
            --agent.expectile=0.9
            --agent.num_qs=2
          )
          ;;
        *) echo "Unknown arm: ${arm}" >&2; exit 1 ;;
      esac

      echo "--- ${env_name} | ${arm} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags="ablation,1step_nqc,${arm}" \
        --seed="${seed}" \
        --env_name="${env_name}" \
        --agent="${agent_path}" \
        --agent.discount="${discount}" \
        "${arm_args[@]}" \
        "$@"
    done
  done
done
