#!/usr/bin/env bash

set -euo pipefail

readonly -a env_names=(
  antmaze-large-navigate-singletask-task1-v0
  cube-double-play-singletask-task2-v0
  puzzle-4x4-play-singletask-task4-v0
  antsoccer-arena-navigate-singletask-task4-v0
)
readonly run_group=qam_vs_noadjoint
readonly -a seeds=(0 1 2 3)
readonly -a arms=(
  qam_sde_endpoint
  qam_sde_qgf
  qam_ode_endpoint
  qam_ode_qgf
)
readonly discount=0.995
readonly horizon_length=5

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    # Observation 1 uses inv_temp = 1 / alpha (not FQL's alpha coefficient).
    case "${env_name}" in
      antmaze-large-*|cube-double-*) inv_temp=1 ;;
      puzzle-4x4-*|antsoccer-arena-*) inv_temp=0.1 ;;
      *) echo "No inv_temp configured for ${env_name}" >&2; exit 1 ;;
    esac
    for arm in "${arms[@]}"; do
      case "${arm}" in
        qam)
          arm_args=(
            --agent=agents/qam.py
          )
          ;;
        qam_sde_endpoint)
          arm_args=(
            --agent=agents/observation1/qam_sde_endpoint.py
          )
          ;;
        qam_sde_qgf)
          arm_args=(
            --agent=agents/observation1/qam_sde_qgf.py
          )
          ;;
        qam_ode_endpoint)
          arm_args=(
            --agent=agents/observation1/qam_ode_endpoint.py
          )
          ;;
        qam_ode_qgf)
          arm_args=(
            --agent=agents/observation1/qam_ode_qgf.py
          )
          ;;
      esac

      echo "--- ${env_name} | ${arm} | seed=${seed} | inv_temp=${inv_temp} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags="obs,${arm}" \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${arm_args[@]}" \
        --agent.discount="${discount}" \
        --agent.inv_temp="${inv_temp}" \
        --agent.num_qs=2 \
        --horizon_length="${horizon_length}"
    done
  done
done
