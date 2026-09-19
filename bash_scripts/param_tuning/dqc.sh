#!/usr/bin/env bash

set -euo pipefail

: "${OGBENCH_DIR:?Set OGBENCH_DIR to the OGBench root directory}"

readonly run_group=tune_dqc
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
        q_agg=mean
        policy_chunk_size=1
        kappa_ds=(0.5 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      antmaze-large-navigate-singletask-task1-v0)
        discount=0.995
        q_agg=mean
        policy_chunk_size=1
        kappa_ds=(0.5 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      antsoccer-arena-navigate-singletask-task4-v0)
        discount=0.995
        q_agg=mean
        policy_chunk_size=1
        kappa_ds=(0.5 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      cube-double-play-singletask-task2-v0)
        discount=0.995
        q_agg=min
        policy_chunk_size=3
        kappa_ds=(0.8 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      cube-quadruple-play-singletask-task2-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/cube-quadruple-play-100m-v0"
        )
        q_agg=min
        policy_chunk_size=3
        kappa_ds=(0.8 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      cube-triple-play-singletask-task2-v0)
        discount=0.995
        q_agg=min
        policy_chunk_size=3
        kappa_ds=(0.8 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      humanoidmaze-giant-navigate-singletask-task1-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/humanoidmaze-giant-navigate-100m-v0"
        )
        q_agg=mean
        policy_chunk_size=1
        kappa_ds=(0.5 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      humanoidmaze-large-navigate-singletask-task1-v0)
        discount=0.999
        q_agg=mean
        policy_chunk_size=1
        kappa_ds=(0.5 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      humanoidmaze-medium-navigate-singletask-task1-v0)
        discount=0.999
        q_agg=mean
        policy_chunk_size=1
        kappa_ds=(0.5 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      puzzle-4x4-play-singletask-task4-v0)
        discount=0.995
        q_agg=mean
        policy_chunk_size=3
        kappa_ds=(0.5 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      puzzle-4x5-play-singletask-task2-v0)
        discount=0.995
        q_agg=mean
        policy_chunk_size=3
        kappa_ds=(0.5 0.7)
        kappa_bs=(0.9 0.8)
        ;;
      puzzle-4x6-play-singletask-task2-v0)
        discount=0.999
        dataset_args=(
          --ogbench_dataset_dir="${OGBENCH_DIR}/data/puzzle-4x6-play-100m-v0"
        )
        q_agg=mean
        policy_chunk_size=3
        kappa_ds=(0.5 0.7)
        kappa_bs=(0.5 0.7)
        ;;
      scene-play-singletask-task2-v0)
        discount=0.995
        q_agg=mean
        policy_chunk_size=3
        kappa_ds=(0.5 0.7)
        kappa_bs=(0.5 0.7)
        ;;
    esac
    for kappa_d in "${kappa_ds[@]}"; do
    for kappa_b in "${kappa_bs[@]}"; do
        echo "--- ${env_name} | dqc | kappa_d=${kappa_d} kappa_b=${kappa_b} | seed=${seed} ---"
        python main.py \
          --run_group="${run_group}" \
          --tags=tune \
          --seed="${seed}" \
          --env_name="${env_name}" \
          "${dataset_args[@]}" \
          --agent=agents/dqc.py \
          --agent.kappa_d="${kappa_d}" \
          --agent.kappa_b="${kappa_b}" \
          --agent.q_agg="${q_agg}" \
          --agent.policy_chunk_size="${policy_chunk_size}" \
          --agent.discount="${discount}" \
          --horizon_length="${horizon_length}"
    done
    done
  done
done
