"""QAM vs QAM-F trajectories in OGBench pointmaze, one panel per action-chunk horizon.

Loads the end-of-offline checkpoint of each run, rolls the policy out, and draws
the resulting paths. QAM and QAM-F share a panel so the two are directly
comparable at each horizon, and every panel uses the same checkpoint step so the
comparison is at equal training.

The maze walls, start and goal all come from the OGBench environment itself
(``maze_map`` and ``task_infos``), so nothing here hardcodes a layout.

Example:
    uv run python bash_scripts/observation/plot_trajectories.py --runs <sweep_dir>
"""

import argparse
import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# The only colours used for text, lines and fills.
WALL = "#ACA795"
QAMF = "#7C7E62"
MARK = "#5E6049"
QAM = "#404230"
TEXT = "#161616"

VARIANTS = (("qam", "QAM", QAM), ("qamf", "QAM-F", QAMF))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="sweep output directory")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("bash_scripts/observation/qam_vs_qamf_trajectories.svg"),
    )
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0, help="rollout RNG seed")
    parser.add_argument("--run-seed", type=int, default=0, help="which training seed to draw")
    parser.add_argument(
        "--step",
        type=int,
        default=None,
        help="checkpoint step; default is the latest step present in every run",
    )
    return parser.parse_args()


def find_runs(root, run_seed, step=None):
    """(horizon, variant) -> (run_dir, step, flags), all sharing one checkpoint step.

    Comparing QAM against QAM-F only means something if both were trained for the
    same number of gradient steps, so the step is forced to be common to every
    selected run rather than taken per-run.
    """
    candidates = {}
    for flags_path in sorted(root.rglob("flags.json")):
        flags = json.load(flags_path.open())
        if int(flags["seed"]) != run_seed:
            continue
        steps = {int(p.stem.split("_")[1]) for p in flags_path.parent.glob("params_*.pkl")}
        if not steps:
            continue
        horizon = int(flags["horizon_length"])
        variant = "qamf" if float(flags["agent"]["fql_alpha"]) > 0 else "qam"
        candidates[(horizon, variant)] = (flags_path.parent, steps, flags)

    if not candidates:
        return {}, None

    common = set.intersection(*(steps for _, steps, _ in candidates.values()))
    if not common:
        raise SystemExit("selected runs share no common checkpoint step")
    chosen = max(common) if step is None else step
    if chosen not in common:
        raise SystemExit(f"step {chosen} not in every run; available: {sorted(common)}")

    return {key: (d, chosen, f) for key, (d, _s, f) in candidates.items()}, chosen


def make_eval_env(env_name):
    import ogbench

    return ogbench.make_env_and_datasets(env_name, env_only=True)


def load_agent(run_dir, step, flags, example_ob, example_ac):
    """Rebuild the agent exactly as main.py does, then restore the checkpoint."""
    from ml_collections import ConfigDict

    from agents import agents as agent_registry
    from utils.flax_utils import restore_agent_with_file

    config = ConfigDict(flags["agent"])
    config["horizon_length"] = flags["horizon_length"]
    agent = agent_registry[config["agent_name"]].create(
        flags["seed"], example_ob, example_ac, config
    )
    return restore_agent_with_file(agent, str(run_dir / f"params_{step}.pkl"))


def rollout(agent, env, horizon, episodes, seed):
    """Run the policy, refreshing the action chunk every ``horizon`` steps."""
    import jax

    action_dim = env.action_space.shape[0]
    paths = []
    rng = jax.random.PRNGKey(seed)
    for episode in range(episodes):
        observation, _ = env.reset(seed=1000 + episode)
        path = [np.asarray(env.unwrapped.get_xy(), dtype=float)]
        queue = []
        for _ in range(env.spec.max_episode_steps or 1000):
            if not queue:
                rng, sample_rng = jax.random.split(rng)
                chunk = np.asarray(
                    agent.sample_actions(observations=observation, rng=sample_rng)
                )
                queue = list(chunk.reshape(-1, action_dim)[:horizon])
            action = np.clip(queue.pop(0), -1.0, 1.0)
            observation, _, terminated, truncated, _ = env.step(action)
            path.append(np.asarray(env.unwrapped.get_xy(), dtype=float))
            if terminated or truncated:
                break
        paths.append(np.array(path))
    return paths


def draw_maze(ax, env):
    """Draw maze_map in xy coordinates, matching the trajectories' frame."""
    u = env.unwrapped
    unit = u._maze_unit
    for i in range(u.maze_map.shape[0]):
        for j in range(u.maze_map.shape[1]):
            if u.maze_map[i, j] == 1:
                x = j * unit - u._offset_x
                y = i * unit - u._offset_y
                ax.add_patch(
                    Rectangle(
                        (x - unit / 2, y - unit / 2), unit, unit,
                        facecolor=WALL, edgecolor="none",
                    )
                )
    rows, cols = u.maze_map.shape
    ax.set_xlim(-unit / 2 - u._offset_x, (cols - 1) * unit - u._offset_x + unit / 2)
    ax.set_ylim((rows - 1) * unit - u._offset_y + unit / 2, -unit / 2 - u._offset_y)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color(WALL)


def main():
    args = parse_args()
    runs, step = find_runs(args.runs, args.run_seed, args.step)
    if not runs:
        raise SystemExit(f"no checkpoints for seed {args.run_seed} under {args.runs}")

    env_name = next(iter(runs.values()))[2]["env_name"]
    env = make_eval_env(env_name)
    env.reset(seed=0)  # populates cur_task_info / the maze goal
    example_ob = np.zeros(env.observation_space.shape, dtype=np.float32)
    example_ac = np.zeros(env.action_space.shape, dtype=np.float32)

    horizons = sorted({h for h, _ in runs})
    fig, axes = plt.subplots(
        1, len(horizons), figsize=(3.1 * len(horizons), 3.4), facecolor="white"
    )
    axes = np.atleast_1d(axes)

    for ax, horizon in zip(axes, horizons):
        draw_maze(ax, env)
        ax.set_facecolor("white")
        for variant, _label, color in VARIANTS:
            entry = runs.get((horizon, variant))
            if entry is None:
                continue
            run_dir, ckpt, flags = entry
            agent = load_agent(run_dir, ckpt, flags, example_ob, example_ac)
            for path in rollout(agent, env, horizon, args.episodes, args.seed):
                ax.plot(path[:, 0], path[:, 1], color=color, lw=1.2, alpha=0.85, zorder=3)
        info = env.unwrapped.cur_task_info
        ax.scatter(*info["init_xy"], s=55, marker="o", color=MARK, zorder=5)
        ax.scatter(*info["goal_xy"], s=120, marker="*", color=MARK, zorder=5)
        ax.set_title(f"H = {horizon}", color=TEXT, fontsize=11)

    handles = [Line2D([], [], color=c, lw=2, label=lab) for _, lab, c in VARIANTS]
    legend = fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=10)
    for text in legend.get_texts():
        text.set_color(TEXT)

    fig.suptitle(
        f"{env_name}  |  QAM vs QAM-F by action-chunk horizon "
        f"(seed {args.run_seed}, {step} gradient steps)",
        color=TEXT,
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.92))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, format="svg", facecolor="white")
    fig.savefig(args.output.with_suffix(".png"), dpi=200, facecolor="white")
    plt.close(fig)
    print(f"wrote {args.output} and {args.output.with_suffix('.png')}")
    print(f"env: {env_name}   common checkpoint step: {step}")


if __name__ == "__main__":
    main()
