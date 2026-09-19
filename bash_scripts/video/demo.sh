#!/usr/bin/env bash
#
# Train the NQA agents used for the demo videos.
#
# Each run is the standard offline (1M) + online (0.5M) schedule from
# bash_scripts/ogbench_run/, with two differences needed for video generation:
#   --online_save_interval  main.py only checkpoints during the offline stage by
#                           default, so the post-online parameters would never
#                           reach disk. This saves them, including step 1.5M.
#   --auto_cleanup=False    otherwise every params_*.pkl is deleted when the run
#                           finishes.
#
# Videos are rendered afterwards from the step-1.5M checkpoint, e.g.
#   MUJOCO_GL=egl python -m utils.render_video \
#     --run_dir=exp/nqa/video/<env_name>/seed_42/<exp_name> \
#     --restore_epoch=1500000 --out_dir=assets --out_name=nqa_<env>
#
# Usage: bash bash_scripts/video/demo.sh [env_name ...]

set -euo pipefail

readonly SEED="${SEED:-42}"
readonly OGBENCH_DIR="${OGBENCH_DIR:-${HOME}/.ogbench}"
readonly PYTHON="${PYTHON:-python}"
readonly OFFLINE_STEPS="${OFFLINE_STEPS:-1000000}"
readonly ONLINE_STEPS="${ONLINE_STEPS:-500000}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"

default_envs=(
  puzzle-4x6-play-singletask-task1-v0
  scene-play-singletask-task5-v0
  cube-quadruple-play-singletask-task1-v0
)
if [[ $# -gt 0 ]]; then
  envs=("$@")
else
  envs=("${default_envs[@]}")
fi

for env_name in "${envs[@]}"; do
  # Per-environment hyperparameters, matching bash_scripts/ogbench_run/.
  case "${env_name}" in
    puzzle-4x6-play-singletask-task1-v0)
      dataset_args=(
        --ogbench_dataset_dir="${OGBENCH_DIR}/data/puzzle-4x6-play-100m-v0"
      )
      agent_args=(--agent.discount=0.999 --agent.inv_temp=0.1 --agent.tr_bound=1)
      ;;
    scene-play-singletask-task5-v0)
      dataset_args=()
      agent_args=(--agent.discount=0.995 --agent.inv_temp=0.03 --agent.tr_bound=-1)
      ;;
    cube-quadruple-play-singletask-task1-v0)
      dataset_args=(
        --ogbench_dataset_dir="${OGBENCH_DIR}/data/cube-quadruple-play-100m-v0"
      )
      agent_args=(--agent.discount=0.999 --agent.inv_temp=1 --agent.tr_bound=1)
      ;;
    *)
      echo "No demo hyperparameters for ${env_name}" >&2
      exit 1
      ;;
  esac

  echo ""
  echo "--- Running task: ${env_name} with nqa (seed ${SEED}) ---"
  "${PYTHON}" main.py \
    --run_group=video \
    --tags=demo \
    --seed="${SEED}" \
    --env_name="${env_name}" \
    --agent=agents/nqa.py \
    --agent.action_horizon_length=3 \
    --agent.expectile=0.9 \
    "${agent_args[@]}" \
    "${dataset_args[@]}" \
    --horizon_length=5 \
    --offline_steps="${OFFLINE_STEPS}" \
    --online_steps="${ONLINE_STEPS}" \
    --save_interval=50000 \
    --online_save_interval=50000 \
    --auto_cleanup=False
  echo ""
done
