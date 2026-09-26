#!/usr/bin/env bash

set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"
readonly dataset_dir="${OGBENCH_DIR}/data/cube-quadruple-play-100m-v0"

readonly -a seeds=(0)
readonly -a jobs=(
  "cube-quadruple-play-singletask-task4-v0 dsrl"
  "cube-quadruple-play-singletask-task4-v0 qam"
  "cube-quadruple-play-singletask-task4-v0 dqc"
  "cube-quadruple-play-singletask-task4-v0 rebrac"
  "cube-quadruple-play-singletask-task4-v0 fql"
  "cube-quadruple-play-singletask-task4-v0 cgq"
  "cube-quadruple-play-singletask-task4-v0 fan"
  "cube-quadruple-play-singletask-task5-v0 ifql"
  "cube-quadruple-play-singletask-task5-v0 dsrl"
  "cube-quadruple-play-singletask-task5-v0 qam"
  "cube-quadruple-play-singletask-task5-v0 dqc"
  "cube-quadruple-play-singletask-task5-v0 rebrac"
  "cube-quadruple-play-singletask-task5-v0 fql"
  "cube-quadruple-play-singletask-task5-v0 cgq"
  "cube-quadruple-play-singletask-task5-v0 fan"
)

for seed in "${seeds[@]}"; do
  for job in "${jobs[@]}"; do
      read -r env_name method <<< "${job}"
      horizon_length=5
      case "${method}" in
        ifql)
          method_args=(
            --agent=agents/ifql.py
            --agent.best_of_n=32
            --agent.kappa=0.95
            --agent.num_qs=2
          )
          ;;
        dsrl)
          method_args=(
            --agent=agents/dsrl.py
            --agent.noise_scale=1.4
            --agent.num_qs=2
          )
          ;;
        qam)
          method_args=(
            --agent=agents/qam.py
            --agent.inv_temp=1
            --agent.fql_alpha=0
            --agent.edit_scale=0
            --agent.num_qs=2
          )
          ;;
        dqc)
          method_args=(
            --agent=agents/dqc.py
            --agent.q_agg=min
            --agent.kappa_d=0.8
            --agent.kappa_b=0.5
            --agent.use_chunk_critic=True
            --agent.best_of_n=32
            --agent.policy_execution_horizon=3
          )
          ;;
        rebrac)
          method_args=(
            --agent=agents/rebrac.py
            --agent.alpha_actor=0.01
            --agent.actor_noise=0.2
            --agent.num_qs=2
          )
          ;;
        fql)
          method_args=(
            --agent=agents/fql.py
            --agent.q_agg=mean
            --agent.alpha=100
            --agent.num_qs=2
          )
          ;;
        cgq)
          method_args=(
            --agent=agents/cgq.py
            --agent.alpha=300
            --agent.step_alpha=300
            --agent.beta=0.01
            --agent.anchor_expectile=0.95
            --agent.policy_execution_horizon=3
          )
          ;;
        fan)
          method_args=(
            --agent=agents/fan.py
            --agent.alpha1=100
            --agent.alpha2=0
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
