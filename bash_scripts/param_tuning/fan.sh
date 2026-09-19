#!/usr/bin/env bash

set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

readonly run_group=tune_fan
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
        expectile=0.9
        alpha1s=(10 30)
        alpha2s=(0.1 0)
        ;;
      antmaze-large-navigate-singletask-task1-v0)
        discount=0.995
        expectile=0.9
        alpha1s=(10 30)
        alpha2s=(0.1 0)
        ;;
      antsoccer-arena-navigate-singletask-task4-v0)
        discount=0.995
        expectile=0.9
        alpha1s=(10 30)
        alpha2s=(0.1 0)
        ;;
      cube-double-play-singletask-task2-v0)
        discount=0.995
        expectile=0.9
        alpha1s=(100 30)
        alpha2s=(0 0.1)
        ;;
      cube-quadruple-play-singletask-task2-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/cube-quadruple-play-100m-v0"
        )
        expectile=0.9
        alpha1s=(100 30)
        alpha2s=(0 0.1)
        ;;
      cube-triple-play-singletask-task2-v0)
        discount=0.995
        expectile=0.9
        alpha1s=(100 30)
        alpha2s=(0 0.1)
        ;;
      humanoidmaze-giant-navigate-singletask-task1-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/humanoidmaze-giant-navigate-100m-v0"
        )
        expectile=0.9
        alpha1s=(10 30)
        alpha2s=(0.1 0)
        ;;
      humanoidmaze-large-navigate-singletask-task1-v0)
        discount=0.999
        expectile=0.9
        alpha1s=(10 30)
        alpha2s=(0.1 0)
        ;;
      humanoidmaze-medium-navigate-singletask-task1-v0)
        discount=0.999
        expectile=0.9
        alpha1s=(10 30)
        alpha2s=(0.1 0)
        ;;
      puzzle-4x4-play-singletask-task4-v0)
        discount=0.995
        expectile=0.9
        alpha1s=(100 30)
        alpha2s=(3 1)
        ;;
      puzzle-4x5-play-singletask-task2-v0)
        discount=0.995
        expectile=0.9
        alpha1s=(100 30)
        alpha2s=(0 0.1)
        ;;
      puzzle-4x6-play-singletask-task2-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/puzzle-4x6-play-100m-v0"
        )
        expectile=0.9
        alpha1s=(100 30)
        alpha2s=(3 1)
        ;;
      scene-play-singletask-task2-v0)
        discount=0.995
        expectile=0.9
        alpha1s=(100 30)
        alpha2s=(0 0.1)
        ;;
    esac
    for alpha1 in "${alpha1s[@]}"; do
    for alpha2 in "${alpha2s[@]}"; do
        echo "--- ${env_name} | fan | alpha1=${alpha1} alpha2=${alpha2} | seed=${seed} ---"
        python main.py \
          --run_group="${run_group}" \
          --tags=tune \
          --seed="${seed}" \
          --env_name="${env_name}" \
          "${dataset_args[@]}" \
          --agent=agents/fan.py \
          --agent.alpha1="${alpha1}" \
          --agent.alpha2="${alpha2}" \
          --agent.expectile="${expectile}" \
          --agent.discount="${discount}" \
          --horizon_length="${horizon_length}"
    done
    done
  done
done
