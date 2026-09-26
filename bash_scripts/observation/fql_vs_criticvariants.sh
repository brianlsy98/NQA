#!/usr/bin/env bash
# Observation 2: FQL policy learning; scalar vs. noise-conditioned TD/QC.
set -euo pipefail

readonly -a env_names=(
  antmaze-large-navigate-singletask-task1-v0
  cube-double-play-singletask-task2-v0
  puzzle-4x4-play-singletask-task4-v0
)
readonly run_group=fql_vs_critic_variants
readonly -a seeds=(0 1 2 3)
readonly -a arms=(fql_td1 fql_td5 nfql_td1 nfql_td5 nfql_qc5)
readonly discount=0.995

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    case "${env_name}" in
      antmaze-large-*) alpha=3 ;;
      cube-double-*|puzzle-4x4-*) alpha=300 ;;
      *) echo "No alpha configured for ${env_name}" >&2; exit 1 ;;
    esac
    for arm in "${arms[@]}"; do
      case "${arm}" in
        *_td1) horizon_length=1; action_chunking=False ;;
        *_td5) horizon_length=5; action_chunking=False ;;
        *_qc5) horizon_length=5; action_chunking=True ;;
        *) echo "Unknown arm: ${arm}" >&2; exit 1 ;;
      esac
      arm_args=()
      case "${arm}" in
        fql_*) agent_path=agents/fql.py ;;
        nfql_*)
          agent_path=agents/observation2/nfql.py
          arm_args+=(--agent.expectile=0.9)
          ;;
      esac

      echo "--- ${env_name} | ${arm} | seed=${seed} | alpha=${alpha} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags="obs,obs2,${arm}" \
        --seed="${seed}" \
        --env_name="${env_name}" \
        --agent="${agent_path}" \
        --agent.action_chunking="${action_chunking}" \
        --agent.discount="${discount}" \
        --agent.alpha="${alpha}" \
        --agent.num_qs=2 \
        --horizon_length="${horizon_length}" \
        "${arm_args[@]}" \
        "$@"
    done
  done
done
