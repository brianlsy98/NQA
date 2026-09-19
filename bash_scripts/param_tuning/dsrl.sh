#!/usr/bin/env bash

set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

readonly run_group=tune_dsrl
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
        noise_scales=(1.2 1 1.4 0.8)
        ;;
      antmaze-large-navigate-singletask-task1-v0)
        discount=0.995
        noise_scales=(0.8 0.6 1 0.4)
        ;;
      antsoccer-arena-navigate-singletask-task4-v0)
        discount=0.995
        noise_scales=(0.8 0.6 1 0.4)
        ;;
      cube-double-play-singletask-task2-v0)
        discount=0.995
        noise_scales=(1 0.8 1.2 0.6)
        ;;
      cube-quadruple-play-singletask-task2-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/cube-quadruple-play-100m-v0"
        )
        noise_scales=(1.4 1.2 1 0.8)
        ;;
      cube-triple-play-singletask-task2-v0)
        discount=0.995
        noise_scales=(1.4 1.2 1 0.8)
        ;;
      humanoidmaze-giant-navigate-singletask-task1-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/humanoidmaze-giant-navigate-100m-v0"
        )
        noise_scales=(0.8 0.6 1 0.4)
        ;;
      humanoidmaze-large-navigate-singletask-task1-v0)
        discount=0.999
        noise_scales=(0.8 0.6 1 0.4)
        ;;
      humanoidmaze-medium-navigate-singletask-task1-v0)
        discount=0.999
        noise_scales=(0.6 0.4 0.8 0.2)
        ;;
      puzzle-4x4-play-singletask-task4-v0)
        discount=0.995
        noise_scales=(1 0.8 1.2 0.6)
        ;;
      puzzle-4x5-play-singletask-task2-v0)
        discount=0.995
        noise_scales=(1 0.8 1.2 0.6)
        ;;
      puzzle-4x6-play-singletask-task2-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/puzzle-4x6-play-100m-v0"
        )
        noise_scales=(1 0.8 1.2 0.6)
        ;;
      scene-play-singletask-task2-v0)
        discount=0.995
        noise_scales=(0.4 0.2 0.6 0.1)
        ;;
    esac
    for noise_scale in "${noise_scales[@]}"; do
      echo "--- ${env_name} | dsrl | noise_scale=${noise_scale} | seed=${seed} ---"
      python main.py \
        --run_group="${run_group}" \
        --tags=tune \
        --seed="${seed}" \
        --env_name="${env_name}" \
        "${dataset_args[@]}" \
        --agent=agents/dsrl.py \
        --agent.noise_scale="${noise_scale}" \
        --agent.num_qs=2 \
        --agent.best_of_n=32 \
        --agent.discount="${discount}" \
        --horizon_length="${horizon_length}"
    done
  done
done
