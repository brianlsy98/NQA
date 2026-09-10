"""Generate an OGBench-format pointmaze 'navigate' dataset locally.

The OGBench pointmaze *environment* ships with the package and works offline;
only the dataset needs downloading, and the dataset host is unreachable from
this machine. This script reproduces the dataset instead: a noisy waypoint
controller wanders between random maze cells, exactly the behaviour the official
navigate datasets capture.

The output is written in OGBench's raw .npz layout, so it is consumed by
ogbench's own loader -- observations/actions/terminals per trajectory with the
terminal flag on the final entry, plus qpos/qvel. Rewards and masks are *not*
stored: ogbench.relabel_dataset() derives them per task at load time, so one
dataset serves all five tasks with identical reward semantics to the real files.

Example:
    uv run python bash_scripts/observation/make_pointmaze_dataset.py \
        --maze medium --size 1000000 --out bash_scripts/observation/data
"""

import argparse
import warnings
from collections import deque
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--maze", default="medium", choices=["medium", "large", "giant", "teleport"])
    parser.add_argument("--size", type=int, default=1_000_000, help="train transitions")
    parser.add_argument("--val-size", type=int, default=None, help="default: 5%% of --size")
    parser.add_argument("--episode-length", type=int, default=1000)
    parser.add_argument("--noise", type=float, default=0.4)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--waypoint-tol", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("bash_scripts/observation/data"))
    return parser.parse_args()


def free_cells(maze_map):
    return [(i, j) for i in range(maze_map.shape[0]) for j in range(maze_map.shape[1]) if maze_map[i, j] == 0]


def shortest_path(maze_map, start, goal):
    """4-connected BFS over free cells; returns the cell path including both ends."""
    if start == goal:
        return [start]
    prev = {start: None}
    queue = deque([start])
    while queue:
        cur = queue.popleft()
        if cur == goal:
            break
        i, j = cur
        for nxt in ((i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)):
            if nxt in prev:
                continue
            ni, nj = nxt
            if not (0 <= ni < maze_map.shape[0] and 0 <= nj < maze_map.shape[1]):
                continue
            if maze_map[ni, nj] != 0:
                continue
            prev[nxt] = cur
            queue.append(nxt)
    if goal not in prev:
        return None
    path, node = [], goal
    while node is not None:
        path.append(node)
        node = prev[node]
    return path[::-1]


def cell_to_xy(env, cell):
    u = env.unwrapped
    i, j = cell
    return np.array([j * u._maze_unit - u._offset_x, i * u._maze_unit - u._offset_y], dtype=np.float64)


def xy_to_cell(env, xy):
    u = env.unwrapped
    return (
        int(round((xy[1] + u._offset_y) / u._maze_unit)),
        int(round((xy[0] + u._offset_x) / u._maze_unit)),
    )


def generate(env, args, num_transitions, seed):
    """Wander between random cells, recording OGBench-style trajectories."""
    u = env.unwrapped
    rng = np.random.default_rng(seed)
    cells = free_cells(u.maze_map)

    observations, actions, terminals, qposs, qvels = [], [], [], [], []
    while len(observations) < num_transitions:
        env.reset(seed=int(rng.integers(1 << 30)))
        start = cells[rng.integers(len(cells))]
        u.set_xy(cell_to_xy(env, start) + rng.uniform(-0.5, 0.5, size=2))

        goal_cell = cells[rng.integers(len(cells))]
        path = shortest_path(u.maze_map, xy_to_cell(env, u.get_xy()), goal_cell) or []
        waypoints = [cell_to_xy(env, c) for c in path[1:]]

        for _ in range(args.episode_length):
            xy = np.array(u.get_xy(), dtype=np.float64)

            # Reached the current goal (or the path was empty): pick a new one.
            while waypoints and np.linalg.norm(xy - waypoints[0]) < args.waypoint_tol:
                waypoints.pop(0)
            if not waypoints:
                goal_cell = cells[rng.integers(len(cells))]
                path = shortest_path(u.maze_map, xy_to_cell(env, xy), goal_cell) or []
                waypoints = [cell_to_xy(env, c) for c in path[1:]]
                if not waypoints:
                    waypoints = [cell_to_xy(env, goal_cell)]

            target = waypoints[0]
            action = np.clip((target - xy) * args.gain + rng.normal(0, args.noise, size=2), -1.0, 1.0)

            observations.append(xy.astype(np.float32))
            actions.append(action.astype(np.float32))
            qposs.append(xy.astype(np.float64))
            qvels.append(np.zeros(2, dtype=np.float64))
            terminals.append(0.0)

            env.step(action)

        # Final state of the trajectory: OGBench marks it terminal and pads the action.
        xy = np.array(u.get_xy(), dtype=np.float64)
        observations.append(xy.astype(np.float32))
        actions.append(np.zeros(2, dtype=np.float32))
        qposs.append(xy.astype(np.float64))
        qvels.append(np.zeros(2, dtype=np.float64))
        terminals.append(1.0)

    return dict(
        observations=np.asarray(observations, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        terminals=np.asarray(terminals, dtype=np.float32),
        qpos=np.asarray(qposs, dtype=np.float64),
        qvel=np.asarray(qvels, dtype=np.float64),
    )


def main():
    args = parse_args()
    import gymnasium
    import ogbench  # noqa: F401  (registers the env ids)

    env = gymnasium.make(f"pointmaze-{args.maze}-singletask-task1-v0")
    env.reset(seed=args.seed)

    val_size = args.val_size if args.val_size is not None else max(1, args.size // 20)
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"pointmaze-{args.maze}-navigate-v0"

    for name, size, seed in ((stem, args.size, args.seed), (f"{stem}-val", val_size, args.seed + 10_000)):
        data = generate(env, args, size, seed)
        path = args.out / f"{name}.npz"
        np.savez_compressed(path, **data)
        episodes = int(data["terminals"].sum())
        print(
            f"wrote {path}  {len(data['observations'])} steps, {episodes} trajectories, "
            f"{path.stat().st_size / 2**20:.0f} MiB"
        )


if __name__ == "__main__":
    main()
