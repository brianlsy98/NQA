#!/usr/bin/env bash
# Tune dqc on one representative task per environment.
set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

# Experiment settings.
readonly run_group=tune_dqc
readonly -a seeds=(0)
readonly horizon_length=5
readonly -a env_names=(
  antmaze-giant-navigate-singletask-task1-v0
  antmaze-large-navigate-singletask-task1-v0
  antsoccer-arena-navigate-singletask-task4-v0
  cube-double-play-singletask-task2-v0
  cube-quadruple-play-singletask-task1-v0
  cube-triple-play-singletask-task1-v0
  humanoidmaze-giant-navigate-singletask-task1-v0
  humanoidmaze-large-navigate-singletask-task1-v0
  humanoidmaze-medium-navigate-singletask-task1-v0
  puzzle-4x4-play-singletask-task4-v0
  puzzle-4x5-play-singletask-task1-v0
  puzzle-4x6-play-singletask-task1-v0
  scene-play-singletask-task2-v0
)

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    # Dataset and discount settings.
    discount=0.995
    dataset_args=()
    case "${env_name}" in
      humanoidmaze-*) discount=0.999 ;;
      cube-quadruple-*|puzzle-4x6-*) discount=0.999 ;;
    esac
    case "${env_name}" in
      cube-quadruple-*)
        dataset_args=(--ogbench_dataset_dir="${OGBENCH_DIR}/data/cube-quadruple-play-100m-v0")
        ;;
      humanoidmaze-giant-*)
        dataset_args=(--ogbench_dataset_dir="${OGBENCH_DIR}/data/humanoidmaze-giant-navigate-100m-v0")
        ;;
      puzzle-4x6-*)
        dataset_args=(--ogbench_dataset_dir="${OGBENCH_DIR}/data/puzzle-4x6-play-100m-v0")
        ;;
    esac

    # Policy execution horizon is independent of the critic horizon.
    case "${env_name}" in
      antmaze-*|antsoccer-*|humanoidmaze-*) policy_execution_horizon=1 ;;
      *) policy_execution_horizon=3 ;;
    esac
    # Full tuning grid; each row contains: kappa_d kappa_b.
    candidates=(
      "0.5 0.5"
      "0.5 0.7"
      "0.5 0.9"
      "0.5 0.95"
      "0.7 0.5"
      "0.7 0.7"
      "0.7 0.9"
      "0.7 0.95"
      "0.9 0.5"
      "0.9 0.7"
      "0.9 0.9"
      "0.9 0.95"
      "0.95 0.5"
      "0.95 0.7"
      "0.95 0.9"
      "0.95 0.95"
    )
    case "${env_name}" in
      cube-*) q_agg=min ;;
      *) q_agg=mean ;;
    esac

    # Training runs. Additional command-line arguments override the defaults.
    for candidate in "${candidates[@]}"; do
      read -r kappa_d kappa_b <<< "${candidate}"
      echo "--- ${env_name} | dqc | kappa_d=${kappa_d} kappa_b=${kappa_b} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=tune,dqc \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${dataset_args[@]}" \
        --agent=agents/dqc.py \
        --agent.kappa_d="${kappa_d}" \
        --agent.kappa_b="${kappa_b}" \
        --agent.q_agg="${q_agg}" \
        --agent.use_chunk_critic=True \
        --agent.policy_execution_horizon="${policy_execution_horizon}" \
        --agent.num_qs=2 \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}" \
        "$@"
    done
  done
done
