#!/usr/bin/env bash

set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"
readonly dataset_dir="${OGBENCH_DIR}/data/humanoidmaze-giant-navigate-100m-v0"

readonly -a seeds=(0 1 2 3 4 5 6 7)
readonly -a env_names=(
  humanoidmaze-giant-navigate-singletask-task1-v0
  humanoidmaze-giant-navigate-singletask-task2-v0
  humanoidmaze-giant-navigate-singletask-task3-v0
  humanoidmaze-giant-navigate-singletask-task4-v0
  humanoidmaze-giant-navigate-singletask-task5-v0
)
readonly -a methods=(cgq dqc dsrl fan fql ifql nqa qam rebrac)

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    for method in "${methods[@]}"; do
      horizon_length=5
      case "${method}" in
        ifql)
          method_args=(
            --agent=agents/ifql.py
            --agent.best_of_n=32
            --agent.kappa=0.8
            --agent.num_qs=2
          )
          ;;
        dsrl)
          method_args=(
            --agent=agents/dsrl.py
            --agent.noise_scale=0.8
            --agent.num_qs=2
          )
          ;;
        nqa)
          method_args=(
            --agent=agents/nqa.py
            --agent.policy_execution_horizon=1
            --agent.inv_temp=1
            --agent.tr_bound=3
            --agent.expectile=0.9
          )
          ;;
        qam)
          method_args=(
            --agent=agents/qam.py
            --agent.inv_temp=0.3
            --agent.num_qs=2
          )
          ;;
        dqc)
          method_args=(
            --agent=agents/dqc.py
            --agent.q_agg=mean
            --agent.kappa_d=0.5
            --agent.kappa_b=0.5
            --agent.use_chunk_critic=True
            --agent.best_of_n=32
            --agent.policy_execution_horizon=1
          )
          ;;
        rebrac)
          method_args=(
            --agent=agents/rebrac.py
            --agent.alpha_actor=0.01
            --agent.actor_noise=0.1
            --agent.num_qs=2
          )
          ;;
        fql)
          method_args=(
            --agent=agents/fql.py
            --agent.q_agg=mean
            --agent.alpha=30
            --agent.num_qs=2
          )
          ;;
        cgq)
          method_args=(
            --agent=agents/cgq.py
            --agent.alpha=100
            --agent.step_alpha=10
            --agent.beta=0.5
            --agent.anchor_expectile=0.8
            --agent.policy_execution_horizon=1
          )
          ;;
        fan)
          method_args=(
            --agent=agents/fan.py
            --agent.alpha1=10
            --agent.alpha2=0.1
            --agent.expectile=0.9
          )
          ;;
      esac

      echo "--- Running ${env_name} with ${method}, seed ${seed} ---"
      python main.py \
        --run_group="${method}" \
        --tags=baseline \
        --seed="${seed}" \
        --env_name="${env_name}" \
        --ogbench_dataset_dir="${dataset_dir}" \
        "${method_args[@]}" \
        --agent.discount=0.999 \
        --horizon_length="${horizon_length}"
    done
  done
done
