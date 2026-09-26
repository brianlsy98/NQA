#!/usr/bin/env bash

set -euo pipefail

readonly -a seeds=(0 1 2 3 4 5 6 7)
readonly -a env_names=(
  puzzle-4x5-play-singletask-task1-v0
  puzzle-4x5-play-singletask-task2-v0
  puzzle-4x5-play-singletask-task3-v0
  puzzle-4x5-play-singletask-task4-v0
  puzzle-4x5-play-singletask-task5-v0
)
readonly -a methods=(cgq dqc dsrl fan fql ifql nqa qam rebrac)

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    for method in "${methods[@]}"; do
      horizon_length=5
      # Baseline runs in exp/ used 0.999; retain NQA's setting without matching five-step logs.
      discount=0.999
      if [[ "${method}" == nqa ]]; then
        discount=0.995
      fi
      case "${method}" in
        ifql)
          method_args=(
            --agent=agents/ifql.py
            --agent.best_of_n=32
            --agent.kappa=0.9
            --agent.num_qs=2
          )
          ;;
        dsrl)
          method_args=(
            --agent=agents/dsrl.py
            --agent.noise_scale=1
            --agent.num_qs=2
          )
          ;;
        nqa)
          method_args=(
            --agent=agents/nqa.py
            --agent.policy_execution_horizon=3
            --agent.inv_temp=0.3
            --agent.tr_bound=3
            --agent.expectile=0.9
          )
          ;;
        qam)
          method_args=(
            --agent=agents/qam.py
            --agent.inv_temp=0.03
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
            --agent.beta=0.1
            --agent.anchor_expectile=0.7
            --agent.policy_execution_horizon=3
          )
          ;;
        fan)
          method_args=(
            --agent=agents/fan.py
            --agent.alpha1=100
            --agent.alpha2=3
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
        "${method_args[@]}" \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}"
    done
  done
done
