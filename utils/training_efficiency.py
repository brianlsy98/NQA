"""Measure wall-clock runtime per training step for every agent.

Run from the repository root, where --agents_dir (default ./agents) resolves:

    python -m utils.training_efficiency
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import time
from pathlib import Path

import jax
import jax.numpy as jnp


ENVIRONMENTS = (
    ("antmaze-large", "navigate"),
    ("antmaze-giant", "navigate"),
    ("antsoccer-arena", "navigate"),
    ("humanoidmaze-medium", "navigate"),
    ("humanoidmaze-large", "navigate"),
    ("humanoidmaze-giant", "navigate"),
    ("cube-double", "play"),
    ("cube-triple", "play"),
    ("cube-quadruple", "play"),
    ("scene", "play"),
    ("puzzle-3x3", "play"),
    ("puzzle-4x4", "play"),
    ("puzzle-4x5", "play"),
    ("puzzle-4x6", "play"),
)


def import_module_from_file(path: Path):
    """Import an agent module without requiring a hard-coded registry."""
    module_name = f"training_efficiency_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def discover_agents(agents_dir: Path):
    """Yield (agent name, class, config factory) for each agent module."""
    for path in sorted(agents_dir.glob("*.py")):
        if path.name == "__init__.py":
            continue

        module = import_module_from_file(path)
        if not hasattr(module, "get_config"):
            raise AttributeError(f"{path} does not define get_config()")

        classes = [
            value
            for name, value in vars(module).items()
            if name.endswith("Agent")
            and isinstance(value, type)
            and value.__module__ == module.__name__
        ]
        if len(classes) != 1:
            raise RuntimeError(
                f"Expected exactly one agent class in {path}, found {len(classes)}"
            )

        config = module.get_config()
        yield config.agent_name, classes[0], module.get_config


def get_environment_dimensions(environment: str, dataset_type: str):
    """Create an OGBench environment and return its state/action dimensions."""
    import ogbench

    environment_name = f"{environment}-{dataset_type}-singletask-v0"
    env = ogbench.make_env_and_datasets(environment_name, env_only=True)
    try:
        observation_shape = env.observation_space.shape
        action_shape = env.action_space.shape
        if len(observation_shape) != 1 or len(action_shape) != 1:
            raise ValueError(
                f"Expected vector spaces for {environment_name}, got "
                f"observation {observation_shape} and action {action_shape}"
            )
        return observation_shape[0], action_shape[0]
    finally:
        env.close()


def configure_agent(config, *, batch_size: int, horizon: int, action_horizon: int):
    """Set values normally supplied by main.py or the environment."""
    config.batch_size = batch_size
    config.horizon_length = horizon

    if hasattr(config, "action_horizon_length"):
        config.action_horizon_length = action_horizon
    if hasattr(config, "policy_chunk_size"):
        config.policy_chunk_size = action_horizon
    if hasattr(config, "encoder"):
        config.encoder = None
    if hasattr(config, "min_reward"):
        config.min_reward = -1.0
    if hasattr(config, "max_reward"):
        config.max_reward = 1.0

    return config


def make_train_batch(batch_size: int, horizon: int, obs_dim: int, action_dim: int):
    """Create the sequence batch returned by Dataset.sample_sequence()."""
    return {
        "observations": jnp.zeros((batch_size, obs_dim), dtype=jnp.float32),
        "actions": jnp.zeros(
            (batch_size, horizon, action_dim), dtype=jnp.float32
        ),
        "next_observations": jnp.zeros(
            (batch_size, horizon, obs_dim), dtype=jnp.float32
        ),
        "rewards": jnp.zeros((batch_size, horizon), dtype=jnp.float32),
        "masks": jnp.ones((batch_size, horizon), dtype=jnp.float32),
        "valid": jnp.ones((batch_size, horizon), dtype=jnp.float32),
    }


def block_until_ready(tree):
    """Synchronize all JAX array leaves in a pytree."""
    for leaf in jax.tree_util.tree_leaves(tree):
        if hasattr(leaf, "block_until_ready"):
            leaf.block_until_ready()


def measure_training_step(agent, batch, agent_name, num_warmup, num_runs):
    """Return synchronized wall-clock seconds per update step."""
    if agent_name == "rebrac":
        actor_freq = agent.config["actor_freq"]

        # ReBRAC has separate compiled paths for critic-only and full updates.
        # Compile both before timing even when --warmup is set to one.
        for full_update in (False, True):
            agent, info = agent.update(batch, full_update=full_update)
            block_until_ready((agent, info))

        for step in range(max(0, num_warmup - 2)):
            full_update = (step + 1) % actor_freq == 0
            agent, info = agent.update(batch, full_update=full_update)
            block_until_ready((agent, info))

        start = time.perf_counter()
        for step in range(1, num_runs + 1):
            full_update = step % actor_freq == 0
            agent, info = agent.update(batch, full_update=full_update)
        block_until_ready((agent, info))
    else:
        # The first call includes JAX compilation, so exclude warmup calls.
        for _ in range(num_warmup):
            agent, info = agent.update(batch)
            block_until_ready((agent, info))

        start = time.perf_counter()
        for _ in range(num_runs):
            agent, info = agent.update(batch)
        block_until_ready((agent, info))

    elapsed = time.perf_counter() - start

    return elapsed / num_runs


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Measure runtime per training update for every agent on the requested "
            "OGBench environments."
        )
    )
    parser.add_argument("--agents_dir", type=Path, default=Path("./agents"))
    parser.add_argument(
        "--agents",
        nargs="+",
        help="Optional agent names to benchmark (default: every agent module).",
    )
    parser.add_argument(
        "--environments",
        nargs="+",
        choices=[environment for environment, _ in ENVIRONMENTS],
        help="Optional environment subset (default: all requested environments).",
    )
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--horizon", type=int, default=5)
    parser.add_argument(
        "--navigation_action_horizon",
        type=int,
        default=1,
        help="Short NQA/CGQ/DQC horizon for navigation tasks (default: 1).",
    )
    parser.add_argument(
        "--play_action_horizon",
        type=int,
        default=3,
        help="Short NQA/CGQ/DQC horizon for play tasks (default: 3).",
    )
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()

    if (
        args.batch < 1
        or args.horizon < 1
        or args.navigation_action_horizon < 1
        or args.play_action_horizon < 1
    ):
        raise SystemExit("Batch size and all horizons must be positive")
    if max(args.navigation_action_horizon, args.play_action_horizon) > args.horizon:
        raise SystemExit("Action horizons must not exceed --horizon")
    if args.warmup < 1 or args.runs < 1:
        raise SystemExit("--warmup and --runs must be positive")
    if not args.agents_dir.is_dir():
        raise SystemExit(f"Agent directory not found: {args.agents_dir}")

    devices = jax.devices()
    print(f"Device: {devices[0].platform} ({devices[0].device_kind})")
    print(
        f"Batch={args.batch}, horizon={args.horizon}, "
        f"navigation_action_horizon={args.navigation_action_horizon}, "
        f"play_action_horizon={args.play_action_horizon}, runs={args.runs}"
    )

    environments = [
        (environment, dataset_type)
        for environment, dataset_type in ENVIRONMENTS
        if args.environments is None or environment in args.environments
    ]
    discovered = list(discover_agents(args.agents_dir))
    if args.agents is not None:
        available_agents = {agent_name for agent_name, _, _ in discovered}
        unknown_agents = sorted(set(args.agents) - available_agents)
        if unknown_agents:
            raise SystemExit(f"Unknown agents: {', '.join(unknown_agents)}")
        discovered = [item for item in discovered if item[0] in args.agents]
    if not any(agent_name == "nqa" for agent_name, _, _ in discovered):
        raise SystemExit("NQA must be included to calculate relative runtimes")

    results = []
    total_benchmarks = len(environments) * len(discovered)
    benchmark_index = 0
    for environment, dataset_type in environments:
        obs_dim, action_dim = get_environment_dimensions(environment, dataset_type)
        action_horizon = (
            args.navigation_action_horizon
            if dataset_type == "navigate"
            else args.play_action_horizon
        )
        example_observation = jnp.zeros((obs_dim,), dtype=jnp.float32)
        example_action = jnp.zeros((action_dim,), dtype=jnp.float32)
        train_batch = make_train_batch(
            args.batch, args.horizon, obs_dim, action_dim
        )

        for agent_name, agent_class, get_config in discovered:
            benchmark_index += 1
            print(
                f"[{benchmark_index}/{total_benchmarks}] Benchmarking "
                f"{agent_name} on {environment}...",
                flush=True,
            )
            config = configure_agent(
                get_config(),
                batch_size=args.batch,
                horizon=args.horizon,
                action_horizon=action_horizon,
            )
            agent = agent_class.create(
                args.seed,
                example_observation,
                example_action,
                config,
            )

            seconds_per_step = measure_training_step(
                agent,
                train_batch,
                agent_name,
                num_warmup=args.warmup,
                num_runs=args.runs,
            )
            results.append(
                (
                    environment,
                    dataset_type,
                    obs_dim,
                    action_dim,
                    action_horizon,
                    agent_name,
                    seconds_per_step,
                )
            )

            del agent
            gc.collect()
            jax.clear_caches()

    agent_names = [agent_name for agent_name, _, _ in discovered]
    agent_width = max(11, *(len(agent_name) for agent_name in agent_names))
    header = f"{'Environment':<20} | {'Metric':<12} | " + " | ".join(
        f"{agent_name:>{agent_width}}" for agent_name in agent_names
    )
    print(f"\n{header}")
    print("-" * len(header))
    relative_rates = {agent_name: [] for agent_name in agent_names}
    for environment, dataset_type in environments:
        environment_results = {
            agent_name: seconds_per_step
            for (
                result_environment,
                _,
                _,
                _,
                _,
                agent_name,
                seconds_per_step,
            ) in results
            if result_environment == environment
        }
        nqa_seconds = environment_results["nqa"]
        runtime_values = " | ".join(
            f"{environment_results[agent_name] * 1e3:>{agent_width}.3f}"
            for agent_name in agent_names
        )
        for agent_name in agent_names:
            relative_rates[agent_name].append(
                environment_results[agent_name] / nqa_seconds
            )
        relative_values = " | ".join(
            f"{environment_results[agent_name] / nqa_seconds:>{agent_width}.2f}x"
            for agent_name in agent_names
        )
        print(f"{environment:<20} | {'ms / step':<12} | {runtime_values}")
        print(f"{dataset_type:<20} | {'vs NQA':<12} | {relative_values}")

    print("-" * len(header))
    average_values = " | ".join(
        f"{sum(relative_rates[agent_name]) / len(relative_rates[agent_name]):>{agent_width}.2f}x"
        for agent_name in agent_names
    )
    print(f"{'AVERAGE':<20} | {'vs NQA':<12} | {average_values}")


if __name__ == "__main__":
    main()
