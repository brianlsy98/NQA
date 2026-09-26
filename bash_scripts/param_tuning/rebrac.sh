#!/usr/bin/env bash
# Tune rebrac on one representative task per environment.
set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

# Experiment settings.
readonly run_group=tune_rebrac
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

    # Candidate configurations; each row contains: alpha_actor.
    case "${env_name}" in
      antmaze-giant-navigate-singletask-task1-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      antmaze-large-navigate-singletask-task1-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      antsoccer-arena-navigate-singletask-task4-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      cube-double-play-singletask-task2-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      cube-quadruple-play-singletask-task1-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      cube-triple-play-singletask-task1-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      humanoidmaze-giant-navigate-singletask-task1-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      humanoidmaze-large-navigate-singletask-task1-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      humanoidmaze-medium-navigate-singletask-task1-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      puzzle-4x4-play-singletask-task4-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      puzzle-4x5-play-singletask-task1-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      puzzle-4x6-play-singletask-task1-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      scene-play-singletask-task2-v0)
        candidates=(
          "0.003"
          "0.01"
          "0.03"
          "0.1"
        )
        ;;
      *)
        echo "Unsupported environment: ${env_name}" >&2
        exit 1
        ;;
    esac

    # Training runs. Additional command-line arguments override the defaults.
    for candidate in "${candidates[@]}"; do
      read -r alpha_actor <<< "${candidate}"
      echo "--- ${env_name} | rebrac | alpha_actor=${alpha_actor} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=tune,rebrac \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${dataset_args[@]}" \
        --agent=agents/rebrac.py \
        --agent.alpha_actor="${alpha_actor}" \
        --agent.actor_noise=0.2 \
        --agent.num_qs=2 \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}" \
        "$@"
    done
  done
done
