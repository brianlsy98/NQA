#!/usr/bin/env bash
# Tune fan on one representative task per environment.
set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

# Experiment settings.
readonly run_group=tune_fan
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

    # Full tuning grid; each row contains: alpha1 alpha2.
    candidates=(
      "10 0"
      "10 0.1"
      "10 0.3"
      "10 1"
      "10 3"
      "30 0"
      "30 0.1"
      "30 0.3"
      "30 1"
      "30 3"
      "100 0"
      "100 0.1"
      "100 0.3"
      "100 1"
      "100 3"
      "300 0"
      "300 0.1"
      "300 0.3"
      "300 1"
      "300 3"
    )

    # Training runs. Additional command-line arguments override the defaults.
    for candidate in "${candidates[@]}"; do
      read -r alpha1 alpha2 <<< "${candidate}"
      echo "--- ${env_name} | fan | alpha1=${alpha1} alpha2=${alpha2} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=tune,fan \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${dataset_args[@]}" \
        --agent=agents/fan.py \
        --agent.alpha1="${alpha1}" \
        --agent.alpha2="${alpha2}" \
        --agent.expectile=0.9 \
        --agent.num_qs=2 \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}" \
        "$@"
    done
  done
done
