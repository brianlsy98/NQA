#!/usr/bin/env bash
# Tune cgq on one representative task per environment.
set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

# Experiment settings.
readonly run_group=tune_cgq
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
    # Full tuning grid; each row contains: alpha step_alpha beta anchor_expectile.
    # Paper tau maps to anchor_expectile, not the target-network update rate.
    case "${env_name}" in
      antmaze-*|antsoccer-*|humanoidmaze-*)
        candidates=(
          "30 10 0.01 0.5"
          "30 10 0.01 0.6"
          "30 10 0.01 0.7"
          "30 10 0.01 0.8"
          "30 10 0.01 0.95"
          "30 10 0.1 0.5"
          "30 10 0.1 0.6"
          "30 10 0.1 0.7"
          "30 10 0.1 0.8"
          "30 10 0.1 0.95"
          "30 10 0.5 0.5"
          "30 10 0.5 0.6"
          "30 10 0.5 0.7"
          "30 10 0.5 0.8"
          "30 10 0.5 0.95"
          "30 10 1 0.5"
          "30 10 1 0.6"
          "30 10 1 0.7"
          "30 10 1 0.8"
          "30 10 1 0.95"
          "30 30 0.01 0.5"
          "30 30 0.01 0.6"
          "30 30 0.01 0.7"
          "30 30 0.01 0.8"
          "30 30 0.01 0.95"
          "30 30 0.1 0.5"
          "30 30 0.1 0.6"
          "30 30 0.1 0.7"
          "30 30 0.1 0.8"
          "30 30 0.1 0.95"
          "30 30 0.5 0.5"
          "30 30 0.5 0.6"
          "30 30 0.5 0.7"
          "30 30 0.5 0.8"
          "30 30 0.5 0.95"
          "30 30 1 0.5"
          "30 30 1 0.6"
          "30 30 1 0.7"
          "30 30 1 0.8"
          "30 30 1 0.95"
          "100 10 0.01 0.5"
          "100 10 0.01 0.6"
          "100 10 0.01 0.7"
          "100 10 0.01 0.8"
          "100 10 0.01 0.95"
          "100 10 0.1 0.5"
          "100 10 0.1 0.6"
          "100 10 0.1 0.7"
          "100 10 0.1 0.8"
          "100 10 0.1 0.95"
          "100 10 0.5 0.5"
          "100 10 0.5 0.6"
          "100 10 0.5 0.7"
          "100 10 0.5 0.8"
          "100 10 0.5 0.95"
          "100 10 1 0.5"
          "100 10 1 0.6"
          "100 10 1 0.7"
          "100 10 1 0.8"
          "100 10 1 0.95"
          "100 30 0.01 0.5"
          "100 30 0.01 0.6"
          "100 30 0.01 0.7"
          "100 30 0.01 0.8"
          "100 30 0.01 0.95"
          "100 30 0.1 0.5"
          "100 30 0.1 0.6"
          "100 30 0.1 0.7"
          "100 30 0.1 0.8"
          "100 30 0.1 0.95"
          "100 30 0.5 0.5"
          "100 30 0.5 0.6"
          "100 30 0.5 0.7"
          "100 30 0.5 0.8"
          "100 30 0.5 0.95"
          "100 30 1 0.5"
          "100 30 1 0.6"
          "100 30 1 0.7"
          "100 30 1 0.8"
          "100 30 1 0.95"
        )
        ;;
      *)
        candidates=(
          "100 100 0.01 0.5"
          "100 100 0.01 0.8"
          "100 100 0.01 0.95"
          "100 100 0.1 0.5"
          "100 100 0.1 0.8"
          "100 100 0.1 0.95"
          "100 100 1 0.5"
          "100 100 1 0.8"
          "100 100 1 0.95"
          "100 300 0.01 0.5"
          "100 300 0.01 0.8"
          "100 300 0.01 0.95"
          "100 300 0.1 0.5"
          "100 300 0.1 0.8"
          "100 300 0.1 0.95"
          "100 300 1 0.5"
          "100 300 1 0.8"
          "100 300 1 0.95"
          "300 100 0.01 0.5"
          "300 100 0.01 0.8"
          "300 100 0.01 0.95"
          "300 100 0.1 0.5"
          "300 100 0.1 0.8"
          "300 100 0.1 0.95"
          "300 100 1 0.5"
          "300 100 1 0.8"
          "300 100 1 0.95"
          "300 300 0.01 0.5"
          "300 300 0.01 0.8"
          "300 300 0.01 0.95"
          "300 300 0.1 0.5"
          "300 300 0.1 0.8"
          "300 300 0.1 0.95"
          "300 300 1 0.5"
          "300 300 1 0.8"
          "300 300 1 0.95"
        )
        ;;
    esac

    # Training runs. Additional command-line arguments override the defaults.
    for candidate in "${candidates[@]}"; do
      read -r alpha step_alpha beta anchor_expectile <<< "${candidate}"
      echo "--- ${env_name} | cgq | alpha=${alpha} step_alpha=${step_alpha} beta=${beta} anchor_expectile=${anchor_expectile} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=tune,cgq \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${dataset_args[@]}" \
        --agent=agents/cgq.py \
        --agent.alpha="${alpha}" \
        --agent.step_alpha="${step_alpha}" \
        --agent.beta="${beta}" \
        --agent.anchor_expectile="${anchor_expectile}" \
        --agent.policy_execution_horizon="${policy_execution_horizon}" \
        --agent.num_qs=2 \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}" \
        "$@"
    done
  done
done
