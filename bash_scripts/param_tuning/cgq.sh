#!/usr/bin/env bash

set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

readonly run_group=tune_cgq
readonly -a seeds=(0)
readonly horizon_length=5

readonly -a env_names=(
  antmaze-giant-navigate-singletask-task1-v0
  antmaze-large-navigate-singletask-task1-v0
  antsoccer-arena-navigate-singletask-task4-v0
  cube-double-play-singletask-task2-v0
  cube-quadruple-play-singletask-task2-v0
  cube-triple-play-singletask-task2-v0
  humanoidmaze-giant-navigate-singletask-task1-v0
  humanoidmaze-large-navigate-singletask-task1-v0
  humanoidmaze-medium-navigate-singletask-task1-v0
  puzzle-4x4-play-singletask-task4-v0
  puzzle-4x5-play-singletask-task2-v0
  puzzle-4x6-play-singletask-task2-v0
  scene-play-singletask-task2-v0
)

for seed in "${seeds[@]}"; do
  for env_name in "${env_names[@]}"; do
    dataset_args=()
    case "${env_name}" in
      antmaze-giant-navigate-singletask-task1-v0)
        discount=0.995
        action_horizon_length=1
        combos=(
          "300 10 0.01 0.8"
          "100 10 0.01 0.8"
          "300 10 0.1 0.8"
          "300 10 0.01 0.7"
        )
        ;;
      antmaze-large-navigate-singletask-task1-v0)
        discount=0.995
        action_horizon_length=1
        combos=(
          "100 10 0.01 0.7"
          "30 10 0.01 0.7"
          "100 10 0.1 0.7"
          "100 10 0.01 0.6"
        )
        ;;
      antsoccer-arena-navigate-singletask-task4-v0)
        discount=0.995
        action_horizon_length=1
        combos=(
          "100 10 0.01 0.7"
          "30 10 0.01 0.7"
          "100 10 0.1 0.7"
          "100 10 0.01 0.6"
        )
        ;;
      cube-double-play-singletask-task2-v0)
        discount=0.995
        action_horizon_length=3
        combos=(
          "100 100 1 0.8"
          "30 100 1 0.8"
          "100 100 0.5 0.8"
          "100 100 1 0.7"
        )
        ;;
      cube-quadruple-play-singletask-task2-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/cube-quadruple-play-100m-v0"
        )
        action_horizon_length=3
        combos=(
          "300 300 0.01 0.95"
          "100 300 0.01 0.95"
          "300 300 0.1 0.95"
          "300 300 0.01 0.8"
        )
        ;;
      cube-triple-play-singletask-task2-v0)
        discount=0.995
        action_horizon_length=3
        combos=(
          "300 300 0.01 0.8"
          "100 300 0.01 0.8"
          "300 300 0.1 0.8"
          "300 300 0.01 0.7"
        )
        ;;
      humanoidmaze-giant-navigate-singletask-task1-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/humanoidmaze-giant-navigate-100m-v0"
        )
        action_horizon_length=1
        combos=(
          "100 10 0.5 0.8"
          "30 10 0.5 0.8"
          "100 10 0.1 0.8"
          "100 10 0.5 0.7"
        )
        ;;
      humanoidmaze-large-navigate-singletask-task1-v0)
        discount=0.999
        action_horizon_length=1
        combos=(
          "100 10 0.5 0.8"
          "30 10 0.5 0.8"
          "100 10 0.1 0.8"
          "100 10 0.5 0.7"
        )
        ;;
      humanoidmaze-medium-navigate-singletask-task1-v0)
        discount=0.999
        action_horizon_length=1
        combos=(
          "100 10 0.5 0.8"
          "30 10 0.5 0.8"
          "100 10 0.1 0.8"
          "100 10 0.5 0.7"
        )
        ;;
      puzzle-4x4-play-singletask-task4-v0)
        discount=0.995
        action_horizon_length=3
        combos=(
          "300 300 0.1 0.5"
          "100 300 0.1 0.5"
          "300 300 0.01 0.5"
          "300 300 0.1 0.6"
        )
        ;;
      puzzle-4x5-play-singletask-task2-v0)
        discount=0.995
        action_horizon_length=3
        combos=(
          "300 300 0.1 0.7"
          "100 300 0.1 0.7"
          "300 300 0.01 0.7"
          "300 300 0.1 0.6"
        )
        ;;
      puzzle-4x6-play-singletask-task2-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/puzzle-4x6-play-100m-v0"
        )
        action_horizon_length=3
        combos=(
          "300 300 0.1 0.5"
          "100 300 0.1 0.5"
          "300 300 0.01 0.5"
          "300 300 0.1 0.6"
        )
        ;;
      scene-play-singletask-task2-v0)
        discount=0.995
        action_horizon_length=3
        combos=(
          "300 100 0.1 0.8"
          "100 100 0.1 0.8"
          "300 100 0.01 0.8"
          "300 100 0.1 0.7"
        )
        ;;
    esac
    for combo in "${combos[@]}"; do
    read -r alpha step_alpha beta anchor_expectile <<< "${combo}"
        echo "--- ${env_name} | cgq | alpha=${alpha} step_alpha=${step_alpha} beta=${beta} anchor_expectile=${anchor_expectile} | seed=${seed} ---"
        python main.py \
          --run_group="${run_group}" \
          --tags=tune \
          --seed="${seed}" \
          --env_name="${env_name}" \
          "${dataset_args[@]}" \
          --agent=agents/cgq.py \
          --agent.alpha="${alpha}" \
          --agent.step_alpha="${step_alpha}" \
          --agent.beta="${beta}" \
          --agent.anchor_expectile="${anchor_expectile}" \
          --agent.action_horizon_length="${action_horizon_length}" \
          --agent.discount="${discount}" \
          --horizon_length="${horizon_length}"
    done
  done
done
