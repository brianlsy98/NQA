#!/usr/bin/env bash
# Tune dsrl on one representative task per environment.
set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

# Experiment settings.
readonly run_group=tune_dsrl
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

    # Full tuning grid; each row contains: noise_scale.
    candidates=(
      "0.1"
      "0.2"
      "0.4"
      "0.6"
      "0.8"
      "1"
      "1.2"
      "1.4"
    )

    # Training runs. Additional command-line arguments override the defaults.
    for candidate in "${candidates[@]}"; do
      read -r noise_scale <<< "${candidate}"
      echo "--- ${env_name} | dsrl | noise_scale=${noise_scale} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=tune,dsrl \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${dataset_args[@]}" \
        --agent=agents/dsrl.py \
        --agent.noise_scale="${noise_scale}" \
        --agent.flow_steps=10 \
        --agent.num_qs=2 \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}" \
        "$@"
    done
  done
done
