#!/usr/bin/env bash
# Tune ifql on one representative task per environment.
set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

# Experiment settings.
readonly run_group=tune_ifql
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

    # Full tuning grid; each row contains: kappa best_of_n.
    candidates=(
      "0.5 16"
      "0.5 32"
      "0.5 64"
      "0.7 16"
      "0.7 32"
      "0.7 64"
      "0.9 16"
      "0.9 32"
      "0.9 64"
      "0.95 16"
      "0.95 32"
      "0.95 64"
    )

    # Training runs. Additional command-line arguments override the defaults.
    for candidate in "${candidates[@]}"; do
      read -r kappa best_of_n <<< "${candidate}"
      echo "--- ${env_name} | ifql | kappa=${kappa} best_of_n=${best_of_n} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=tune,ifql \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${dataset_args[@]}" \
        --agent=agents/ifql.py \
        --agent.kappa="${kappa}" \
        --agent.best_of_n="${best_of_n}" \
        --agent.flow_steps=10 \
        --agent.num_qs=2 \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}" \
        "$@"
    done
  done
done
