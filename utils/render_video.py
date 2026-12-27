"""Render a video of a trained agent acting in its OGBench environment.

Rebuilds the agent from a run's `flags.json`, restores a `params_*.pkl`
checkpoint, rolls out episodes, and writes an mp4 per episode via ffmpeg.

Run as a module from the repository root, so that `agents`, `envs`, and `utils`
are importable:

    MUJOCO_GL=egl python -m utils.render_video \
        --run_dir=exp/nqa/nqa_mlpsize/humanoidmaze-giant-navigate-singletask-task2-v0/seed_0/581fb... \
        --restore_epoch=1000000 --episodes=10 --out_dir=assets
"""

import glob
import json
import os
import subprocess

import jax
import numpy as np
from absl import app, flags

from agents import agents
from envs.ogbench_utils import make_ogbench_env_and_datasets
from utils.flax_utils import restore_agent_with_file

FLAGS = flags.FLAGS

flags.DEFINE_string('run_dir', None, 'Run directory containing flags.json and params_*.pkl.')
flags.DEFINE_integer('restore_epoch', None, 'Checkpoint step to restore. Defaults to the latest.')
flags.DEFINE_string('out_dir', 'assets/videos', 'Directory to write the mp4s into.')
flags.DEFINE_integer('episodes', 5, 'Number of episodes to roll out.')
flags.DEFINE_integer('seed', 0, 'Sampling seed.')
flags.DEFINE_integer('frame_skip', 10, 'Environment steps between rendered frames.')
flags.DEFINE_integer('fps', 30, 'Output video frame rate.')
flags.DEFINE_integer('width', 720, 'Render width.')
flags.DEFINE_integer('height', 720, 'Render height.')
flags.DEFINE_bool('follow_humanoid', False, 'Track the humanoid with a close, angled camera.')
flags.DEFINE_integer('max_steps', 0, 'Cap on environment steps per episode (0 = env default).')
flags.DEFINE_bool('successes_only', True, 'Keep only episodes that reach the goal.')
flags.DEFINE_integer('hold_frames', 15, 'Frames to repeat at the end of a successful episode.')
flags.DEFINE_string('out_name', None, 'Base filename for the output. Defaults to an auto-generated name.')
flags.DEFINE_integer('max_videos', 0, 'Stop after writing this many videos (0 = no limit).')


def write_mp4(frames, path, fps):
    """Pipe raw RGB frames into ffmpeg. Avoids needing imageio/moviepy."""
    height, width = frames[0].shape[:2]
    cmd = [
        'ffmpeg', '-y', '-loglevel', 'error',
        '-f', 'rawvideo', '-pix_fmt', 'rgb24',
        '-s', f'{width}x{height}', '-r', str(fps), '-i', '-',
        '-an', '-vcodec', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20',
        path,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for frame in frames:
        proc.stdin.write(np.ascontiguousarray(frame, dtype=np.uint8).tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, f'ffmpeg failed for {path}'


def rollout(agent, env, rng, action_dim, max_steps, frame_skip, follow_humanoid=False, seed=None):
    """Run one episode, returning (frames, success, steps)."""
    observation, _ = env.reset(seed=seed)

    def render_frame():
        if follow_humanoid:
            maze = env.unwrapped
            camera = maze.custom_camera
            camera.distance = 9.5
            camera.elevation = -70
            camera.lookat[:2] = maze.data.qpos[:2]
            camera.lookat[2] = 0.8
        return env.render().copy()

    frames = [render_frame()]
    action_queue = []
    success = False
    step = 0
    step_limit = max_steps or np.inf

    while step < step_limit:
        if len(action_queue) == 0:
            rng, key = jax.random.split(rng)
            chunk = np.array(agent.sample_actions(observations=observation, rng=key))
            action_queue = list(chunk.reshape(-1, action_dim))

        action = action_queue.pop(0)
        observation, _, terminated, truncated, info = env.step(np.clip(action, -1, 1))
        step += 1

        if info.get('success', 0.0) > 0:
            success = True

        done = terminated or truncated or success
        if step % frame_skip == 0 or done:
            frames.append(render_frame())
        if done:
            break

    return frames, success, step, rng


def main(_):
    assert FLAGS.run_dir is not None, '--run_dir is required'
    run_dir = FLAGS.run_dir.rstrip('/')

    with open(os.path.join(run_dir, 'flags.json')) as f:
        run_flags = json.load(f)
    env_name = run_flags['env_name']
    config = dict(run_flags['agent'])
    if 'policy_execution_horizon' not in config and 'action_horizon_length' in config:
        config['policy_execution_horizon'] = config['action_horizon_length']
    config['horizon_length'] = run_flags['horizon_length']

    restore_epoch = FLAGS.restore_epoch
    if restore_epoch is None:
        epochs = sorted(
            int(os.path.basename(p)[len('params_'):-len('.pkl')])
            for p in glob.glob(os.path.join(run_dir, 'params_*.pkl'))
        )
        assert epochs, f'no params_*.pkl in {run_dir}'
        restore_epoch = epochs[-1]
    ckpt_path = os.path.join(run_dir, f'params_{restore_epoch}.pkl')

    env = make_ogbench_env_and_datasets(
        env_name,
        env_only=True,
        render_mode='rgb_array',
        width=FLAGS.width,
        height=FLAGS.height,
    )

    # create() expects per-step actions; saved action_dim conventions vary by agent.
    ob_dim = int(np.prod(config['ob_dims']))
    step_action_dim = int(np.prod(env.action_space.shape))
    ex_observations = np.zeros((ob_dim,), dtype=np.float32)
    ex_actions = np.zeros((step_action_dim,), dtype=np.float32)

    agent = agents[config['agent_name']].create(FLAGS.seed, ex_observations, ex_actions, config)
    agent = restore_agent_with_file(agent, ckpt_path)

    os.makedirs(FLAGS.out_dir, exist_ok=True)
    np.random.seed(FLAGS.seed)
    env.action_space.seed(FLAGS.seed)
    rng = jax.random.PRNGKey(FLAGS.seed)
    kept = 0
    for episode in range(FLAGS.episodes):
        frames, success, steps, rng = rollout(
            agent, env, rng, step_action_dim, FLAGS.max_steps, FLAGS.frame_skip,
            follow_humanoid=FLAGS.follow_humanoid and env_name.startswith("humanoidmaze-"),
            seed=FLAGS.seed + episode,
        )
        print(f'episode {episode}: success={success} steps={steps} frames={len(frames)}', flush=True)

        if FLAGS.successes_only and not success:
            continue

        if success:
            frames.extend([frames[-1]] * FLAGS.hold_frames)

        tag = 'success' if success else 'fail'
        if FLAGS.out_name is None:
            name = f'{config["agent_name"]}_{env_name}_{restore_epoch}_ep{episode}_{tag}.mp4'
        elif kept == 0:
            name = f'{FLAGS.out_name}.mp4'
        else:
            name = f'{FLAGS.out_name}_{kept}.mp4'
        path = os.path.join(FLAGS.out_dir, name)
        write_mp4(frames, path, FLAGS.fps)
        print(f'wrote {path}', flush=True)
        kept += 1

        if FLAGS.max_videos and kept >= FLAGS.max_videos:
            break

    print(f'kept {kept}/{FLAGS.episodes} episodes')


if __name__ == '__main__':
    app.run(main)
