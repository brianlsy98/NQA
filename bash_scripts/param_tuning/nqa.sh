#!/usr/bin/env bash
# Tune nqa on one representative task per environment.
set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

# Experiment settings.
readonly run_group=tune_nqa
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
    # Full tuning grid; each row contains: alpha inv_temp tr_bound.
    # Paper alpha maps to inv_temp=1/alpha; -1 disables adjoint clipping.
    candidates=(
      "0.3 3.3333333333333335 -1"
      "0.3 3.3333333333333335 1"
      "0.3 3.3333333333333335 3"
      "1 1 -1"
      "1 1 1"
      "1 1 3"
      "3 0.33333333333333331 -1"
      "3 0.33333333333333331 1"
      "3 0.33333333333333331 3"
      "10 0.10000000000000001 -1"
      "10 0.10000000000000001 1"
      "10 0.10000000000000001 3"
      "30 0.033333333333333333 -1"
      "30 0.033333333333333333 1"
      "30 0.033333333333333333 3"
    )

    # Training runs. Additional command-line arguments override the defaults.
    for candidate in "${candidates[@]}"; do
      read -r alpha inv_temp tr_bound <<< "${candidate}"
      echo "--- ${env_name} | nqa | alpha=${alpha} inv_temp=${inv_temp} tr_bound=${tr_bound} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=tune,nqa \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${dataset_args[@]}" \
        --agent=agents/nqa.py \
        --agent.inv_temp="${inv_temp}" \
        --agent.tr_bound="${tr_bound}" \
        --agent.policy_execution_horizon="${policy_execution_horizon}" \
        --agent.expectile=0.9 \
        --agent.num_qs=2 \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}" \
        "$@"
    done
  done
done
