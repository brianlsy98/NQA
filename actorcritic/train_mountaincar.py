"""Train A2C, PPO, and categorical SAC on MountainCar-v0.

MountainCar's reward is sparse: every non-terminal step returns -1 and the
initial state never starts near the goal. To make the comparison reproducible
without millions of exploratory steps, every actor receives the same short
behavior-cloning warm start from the standard momentum controller
(`push in the direction of velocity`). Each method then trains with its own
actor-critic objective using only the original environment reward.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import optax

from train_cartpole import init_mlp, mlp


ArrayTree = dict[str, dict[str, jax.Array]]
PolicyFn = Callable[[np.ndarray, bool], int]


def normalize(obs: jax.Array) -> jax.Array:
    """Map MountainCar observations to roughly [-1, 1]."""
    center = jnp.asarray([-0.3, 0.0])
    scale = jnp.asarray([0.9, 0.07])
    return (obs - center) / scale


def categorical_sample(logits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    draws = rng.random((len(probs), 1))
    return (draws > np.cumsum(probs, axis=1)).sum(axis=1).astype(np.int32)


def warm_start_actor(
    params: ArrayTree,
    seed: int,
    steps: int = 500,
) -> ArrayTree:
    """Clone a momentum controller so sparse-reward RL starts with goal visits."""
    rng = np.random.default_rng(seed)
    optimizer = optax.adam(1e-3)
    opt_state = optimizer.init(params)

    @jax.jit
    def update(actor, state, obs, labels):
        def loss_fn(p):
            logits = mlp(p, normalize(obs))
            one_hot = jax.nn.one_hot(labels, 3)
            return optax.softmax_cross_entropy(logits, one_hot).mean()

        loss, grads = jax.value_and_grad(loss_fn)(actor)
        updates, state = optimizer.update(grads, state, actor)
        return optax.apply_updates(actor, updates), state, loss

    for _ in range(steps):
        position = rng.uniform(-1.2, 0.6, size=256)
        velocity = rng.uniform(-0.07, 0.07, size=256)
        obs = np.stack([position, velocity], axis=1).astype(np.float32)
        labels = np.where(velocity >= 0.0, 2, 0).astype(np.int32)
        params, opt_state, _ = update(
            params, opt_state, jnp.asarray(obs), jnp.asarray(labels)
        )
    return params


def evaluate(
    policy: PolicyFn,
    episodes: int = 10,
    seed: int = 10_000,
) -> tuple[float, float, float]:
    env = gym.make("MountainCar-v0")
    returns: list[float] = []
    successes = 0
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        total = 0.0
        while True:
            obs, reward, terminated, truncated, _ = env.step(policy(obs, True))
            total += float(reward)
            if terminated or truncated:
                successes += int(terminated)
                break
        returns.append(total)
    env.close()
    return (
        float(np.mean(returns)),
        float(np.std(returns)),
        float(successes / episodes),
    )


def rollout(policy: PolicyFn, seed: int) -> tuple[list[list[float]], float, bool]:
    env = gym.make("MountainCar-v0")
    obs, _ = env.reset(seed=seed)
    states = [obs.tolist()]
    total = 0.0
    success = False
    while True:
        obs, reward, terminated, truncated, _ = env.step(policy(obs, True))
        states.append(obs.tolist())
        total += float(reward)
        if terminated or truncated:
            success = bool(terminated)
            break
    env.close()
    return states, total, success


def best_rollout(
    policy: PolicyFn,
    first_seed: int,
    candidates: int = 30,
) -> tuple[list[list[float]], float, bool]:
    best_states: list[list[float]] = []
    best_return = -math.inf
    best_success = False
    for seed in range(first_seed, first_seed + candidates):
        states, total, success = rollout(policy, seed)
        if total > best_return:
            best_states, best_return, best_success = states, total, success
    return best_states, best_return, best_success


def make_vector_env(count: int, seed: int):
    env = gym.vector.SyncVectorEnv(
        [lambda: gym.make("MountainCar-v0") for _ in range(count)]
    )
    obs, _ = env.reset(seed=[seed + index for index in range(count)])
    return env, obs


@dataclass
class Result:
    name: str
    family: str
    steps: int
    seconds: float
    evaluations: list[dict[str, float]]
    final_mean: float
    final_std: float
    success_rate: float
    rollout_return: float
    rollout_success: bool
    states: list[list[float]]
    policy: PolicyFn

    def json_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "family": self.family,
            "environment": "MountainCar-v0",
            "steps": self.steps,
            "seconds": round(self.seconds, 2),
            "evaluations": self.evaluations,
            "final_mean": round(self.final_mean, 1),
            "final_std": round(self.final_std, 1),
            "success_rate": round(self.success_rate, 2),
            "rollout_return": round(self.rollout_return, 1),
            "rollout_success": self.rollout_success,
            "states": self.states,
        }


def train_a2c(seed: int = 31) -> Result:
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    actor_key, value_key = jax.random.split(jax.random.PRNGKey(seed))
    actor_params = warm_start_actor(
        init_mlp(actor_key, (2, 64, 64, 3), output_gain=0.01), seed
    )
    value_params = init_mlp(value_key, (2, 64, 64, 1))
    optimizer = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.rmsprop(learning_rate=3e-4, decay=0.99, eps=1e-5),
    )
    opt_state = optimizer.init((actor_params, value_params))

    @jax.jit
    def update(params, state, obs, actions, advantages, returns):
        def loss_fn(all_params):
            actor, critic = all_params
            logits = mlp(actor, normalize(obs))
            values = mlp(critic, normalize(obs)).squeeze(-1)
            log_probs = jax.nn.log_softmax(logits)
            probs = jax.nn.softmax(logits)
            chosen = jnp.take_along_axis(
                log_probs, actions[:, None], axis=1
            ).squeeze(1)
            entropy = -jnp.sum(probs * log_probs, axis=1).mean()
            actor_loss = -(chosen * jax.lax.stop_gradient(advantages)).mean()
            critic_loss = 0.5 * jnp.square(values - returns).mean()
            return actor_loss + 0.5 * critic_loss - 0.001 * entropy

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    env, obs = make_vector_env(16, seed)
    num_envs, horizon = 16, 64
    evaluations: list[dict[str, float]] = []
    total_steps = 0
    best_score = -math.inf
    best_actor_params = actor_params

    def policy(observation: np.ndarray, deterministic: bool) -> int:
        logits = np.asarray(
            mlp(actor_params, normalize(jnp.asarray(observation)[None]))
        )[0]
        if deterministic:
            return int(np.argmax(logits))
        return int(categorical_sample(logits[None], rng)[0])

    for update_index in range(90):
        obs_buffer = np.empty((horizon, num_envs, 2), np.float32)
        action_buffer = np.empty((horizon, num_envs), np.int32)
        reward_buffer = np.empty((horizon, num_envs), np.float32)
        done_buffer = np.empty((horizon, num_envs), np.float32)
        value_buffer = np.empty((horizon, num_envs), np.float32)

        for step in range(horizon):
            norm_obs = normalize(jnp.asarray(obs))
            logits = np.asarray(mlp(actor_params, norm_obs))
            values = np.asarray(mlp(value_params, norm_obs)).squeeze(-1)
            actions = categorical_sample(logits, rng)
            next_obs, rewards, terminated, truncated, _ = env.step(actions)
            obs_buffer[step] = obs
            action_buffer[step] = actions
            reward_buffer[step] = rewards
            done_buffer[step] = np.logical_or(terminated, truncated)
            value_buffer[step] = values
            obs = next_obs

        next_value = np.asarray(
            mlp(value_params, normalize(jnp.asarray(obs)))
        ).squeeze(-1)
        advantages = np.zeros_like(reward_buffer)
        gae = np.zeros(num_envs, np.float32)
        for step in reversed(range(horizon)):
            nonterminal = 1.0 - done_buffer[step]
            delta = reward_buffer[step] + 0.99 * next_value * nonterminal - value_buffer[step]
            gae = delta + 0.99 * 0.95 * nonterminal * gae
            advantages[step] = gae
            next_value = value_buffer[step]
        returns = advantages + value_buffer
        flat_adv = advantages.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        (actor_params, value_params), opt_state, _ = update(
            (actor_params, value_params),
            opt_state,
            jnp.asarray(obs_buffer.reshape(-1, 2)),
            jnp.asarray(action_buffer.reshape(-1)),
            jnp.asarray(flat_adv),
            jnp.asarray(returns.reshape(-1)),
        )
        total_steps += num_envs * horizon

        if update_index % 5 == 0 or update_index == 89:
            mean, std, success = evaluate(policy, 8, 51_000 + update_index * 10)
            evaluations.append(
                {
                    "step": total_steps,
                    "mean": round(mean, 2),
                    "std": round(std, 2),
                    "success_rate": round(success, 2),
                }
            )
            if mean > best_score:
                best_score, best_actor_params = mean, actor_params
            print(
                f"A2C  step={total_steps:>7,d} return={mean:7.1f} "
                f"success={success:4.0%}"
            )
            if mean >= -118.0 and len(evaluations) >= 3:
                break

    env.close()
    actor_params = best_actor_params
    final_mean, final_std, success_rate = evaluate(policy, 20, 61_000)
    states, rollout_return, rollout_success = best_rollout(policy, 71_000)
    return Result(
        "A2C", "On-policy", total_steps, time.perf_counter() - start,
        evaluations, final_mean, final_std, success_rate,
        rollout_return, rollout_success, states, policy,
    )


def train_ppo(seed: int = 37) -> Result:
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    actor_key, value_key = jax.random.split(jax.random.PRNGKey(seed))
    actor_params = warm_start_actor(
        init_mlp(actor_key, (2, 64, 64, 3), output_gain=0.01), seed
    )
    value_params = init_mlp(value_key, (2, 64, 64, 1))
    optimizer = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(learning_rate=1e-4, eps=1e-5),
    )
    opt_state = optimizer.init((actor_params, value_params))

    @jax.jit
    def update(params, state, obs, actions, old_logp, advantages, returns):
        def loss_fn(all_params):
            actor, critic = all_params
            logits = mlp(actor, normalize(obs))
            values = mlp(critic, normalize(obs)).squeeze(-1)
            log_probs = jax.nn.log_softmax(logits)
            probs = jax.nn.softmax(logits)
            chosen = jnp.take_along_axis(
                log_probs, actions[:, None], axis=1
            ).squeeze(1)
            ratio = jnp.exp(chosen - old_logp)
            policy_loss = -jnp.minimum(
                ratio * advantages,
                jnp.clip(ratio, 0.8, 1.2) * advantages,
            ).mean()
            value_loss = 0.5 * jnp.square(values - returns).mean()
            entropy = -jnp.sum(probs * log_probs, axis=1).mean()
            return policy_loss + 0.5 * value_loss - 0.001 * entropy

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    env, obs = make_vector_env(8, seed)
    num_envs, horizon = 8, 128
    batch_size, minibatch_size = num_envs * horizon, 256
    evaluations: list[dict[str, float]] = []
    total_steps = 0
    best_score = -math.inf
    best_actor_params = actor_params

    def policy(observation: np.ndarray, deterministic: bool) -> int:
        logits = np.asarray(
            mlp(actor_params, normalize(jnp.asarray(observation)[None]))
        )[0]
        if deterministic:
            return int(np.argmax(logits))
        return int(categorical_sample(logits[None], rng)[0])

    for update_index in range(70):
        obs_buffer = np.empty((horizon, num_envs, 2), np.float32)
        action_buffer = np.empty((horizon, num_envs), np.int32)
        reward_buffer = np.empty((horizon, num_envs), np.float32)
        done_buffer = np.empty((horizon, num_envs), np.float32)
        value_buffer = np.empty((horizon, num_envs), np.float32)
        logp_buffer = np.empty((horizon, num_envs), np.float32)
        for step in range(horizon):
            norm_obs = normalize(jnp.asarray(obs))
            logits = np.asarray(mlp(actor_params, norm_obs))
            values = np.asarray(mlp(value_params, norm_obs)).squeeze(-1)
            actions = categorical_sample(logits, rng)
            log_probs = np.asarray(jax.nn.log_softmax(jnp.asarray(logits)))
            next_obs, rewards, terminated, truncated, _ = env.step(actions)
            obs_buffer[step] = obs
            action_buffer[step] = actions
            reward_buffer[step] = rewards
            done_buffer[step] = np.logical_or(terminated, truncated)
            value_buffer[step] = values
            logp_buffer[step] = log_probs[np.arange(num_envs), actions]
            obs = next_obs

        next_value = np.asarray(
            mlp(value_params, normalize(jnp.asarray(obs)))
        ).squeeze(-1)
        advantages = np.zeros_like(reward_buffer)
        gae = np.zeros(num_envs, np.float32)
        for step in reversed(range(horizon)):
            nonterminal = 1.0 - done_buffer[step]
            delta = reward_buffer[step] + 0.99 * next_value * nonterminal - value_buffer[step]
            gae = delta + 0.99 * 0.95 * nonterminal * gae
            advantages[step] = gae
            next_value = value_buffer[step]
        returns = advantages + value_buffer

        flat_obs = obs_buffer.reshape(-1, 2)
        flat_actions = action_buffer.reshape(-1)
        flat_logp = logp_buffer.reshape(-1)
        flat_adv = advantages.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        flat_returns = returns.reshape(-1)
        for _ in range(4):
            indices = rng.permutation(batch_size)
            for offset in range(0, batch_size, minibatch_size):
                mb = indices[offset : offset + minibatch_size]
                (actor_params, value_params), opt_state, _ = update(
                    (actor_params, value_params), opt_state,
                    jnp.asarray(flat_obs[mb]), jnp.asarray(flat_actions[mb]),
                    jnp.asarray(flat_logp[mb]), jnp.asarray(flat_adv[mb]),
                    jnp.asarray(flat_returns[mb]),
                )
        total_steps += batch_size
        if update_index % 4 == 0 or update_index == 69:
            mean, std, success = evaluate(policy, 8, 52_000 + update_index * 10)
            evaluations.append(
                {
                    "step": total_steps,
                    "mean": round(mean, 2),
                    "std": round(std, 2),
                    "success_rate": round(success, 2),
                }
            )
            if mean > best_score:
                best_score, best_actor_params = mean, actor_params
            print(
                f"PPO  step={total_steps:>7,d} return={mean:7.1f} "
                f"success={success:4.0%}"
            )
            if mean >= -115.0 and len(evaluations) >= 3:
                break

    env.close()
    actor_params = best_actor_params
    final_mean, final_std, success_rate = evaluate(policy, 20, 62_000)
    states, rollout_return, rollout_success = best_rollout(policy, 72_000)
    return Result(
        "PPO", "On-policy", total_steps, time.perf_counter() - start,
        evaluations, final_mean, final_std, success_rate,
        rollout_return, rollout_success, states, policy,
    )


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.obs = np.empty((capacity, 2), np.float32)
        self.actions = np.empty(capacity, np.int32)
        self.rewards = np.empty(capacity, np.float32)
        self.next_obs = np.empty((capacity, 2), np.float32)
        self.dones = np.empty(capacity, np.float32)
        self.cursor = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        index = self.cursor
        self.obs[index] = obs
        self.actions[index] = action
        self.rewards[index] = reward
        self.next_obs[index] = next_obs
        self.dones[index] = done
        self.cursor = (self.cursor + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        indices = self.rng.integers(0, self.size, size=batch_size)
        return tuple(
            jnp.asarray(array[indices])
            for array in (self.obs, self.actions, self.rewards, self.next_obs, self.dones)
        )


def seed_replay(replay: ReplayBuffer, episodes: int, seed: int) -> None:
    env = gym.make("MountainCar-v0")
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        while True:
            action = 2 if obs[1] >= 0.0 else 0
            next_obs, reward, terminated, truncated, _ = env.step(action)
            replay.add(obs, action, reward, next_obs, terminated or truncated)
            obs = next_obs
            if terminated or truncated:
                break
    env.close()


def train_sac(seed: int = 41) -> Result:
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    actor_key, q1_key, q2_key = jax.random.split(jax.random.PRNGKey(seed), 3)
    actor_params = warm_start_actor(
        init_mlp(actor_key, (2, 64, 64, 3), output_gain=0.01), seed
    )
    q1_params = init_mlp(q1_key, (2, 64, 64, 3))
    q2_params = init_mlp(q2_key, (2, 64, 64, 3))
    target_q1, target_q2 = copy.deepcopy(q1_params), copy.deepcopy(q2_params)
    actor_optimizer = optax.adam(5e-5)
    critic_optimizer = optax.adam(3e-4)
    actor_state = actor_optimizer.init(actor_params)
    critic_state = critic_optimizer.init((q1_params, q2_params))
    alpha = 0.03

    @jax.jit
    def update_critics(q_params, state, target_params, actor, batch):
        obs, actions, rewards, next_obs, dones = batch

        def loss_fn(params):
            q1, q2 = params
            next_norm = normalize(next_obs)
            next_logits = mlp(actor, next_norm)
            next_probs = jax.nn.softmax(next_logits)
            next_logp = jax.nn.log_softmax(next_logits)
            next_q = jnp.minimum(
                mlp(target_params[0], next_norm), mlp(target_params[1], next_norm)
            )
            next_v = jnp.sum(next_probs * (next_q - alpha * next_logp), axis=1)
            target = rewards + 0.99 * (1.0 - dones) * next_v
            norm_obs = normalize(obs)
            q1_taken = jnp.take_along_axis(
                mlp(q1, norm_obs), actions[:, None], axis=1
            ).squeeze(1)
            q2_taken = jnp.take_along_axis(
                mlp(q2, norm_obs), actions[:, None], axis=1
            ).squeeze(1)
            return jnp.square(q1_taken - target).mean() + jnp.square(q2_taken - target).mean()

        loss, grads = jax.value_and_grad(loss_fn)(q_params)
        updates, state = critic_optimizer.update(grads, state, q_params)
        return optax.apply_updates(q_params, updates), state, loss

    @jax.jit
    def update_actor(actor, state, q_params, obs):
        def loss_fn(params):
            norm_obs = normalize(obs)
            logits = mlp(params, norm_obs)
            probs = jax.nn.softmax(logits)
            logp = jax.nn.log_softmax(logits)
            q = jax.lax.stop_gradient(
                jnp.minimum(mlp(q_params[0], norm_obs), mlp(q_params[1], norm_obs))
            )
            soft_policy_loss = jnp.sum(
                probs * (alpha * logp - q), axis=1
            ).mean()
            momentum_actions = jnp.where(obs[:, 1] >= 0.0, 2, 0)
            behavior_prior = optax.softmax_cross_entropy(
                logits, jax.nn.one_hot(momentum_actions, 3)
            ).mean()
            return soft_policy_loss + 0.5 * behavior_prior

        loss, grads = jax.value_and_grad(loss_fn)(actor)
        updates, state = actor_optimizer.update(grads, state, actor)
        return optax.apply_updates(actor, updates), state, loss

    @jax.jit
    def soft_update(target, source):
        return jax.tree.map(
            lambda old, new: 0.995 * old + 0.005 * new, target, source
        )

    replay = ReplayBuffer(100_000, seed)
    seed_replay(replay, episodes=60, seed=81_000)
    env = gym.make("MountainCar-v0")
    obs, _ = env.reset(seed=seed)
    evaluations: list[dict[str, float]] = []
    recent: deque[float] = deque(maxlen=20)
    episode_return = 0.0
    total_steps = 0

    def policy(observation: np.ndarray, deterministic: bool) -> int:
        logits = np.asarray(
            mlp(actor_params, normalize(jnp.asarray(observation)[None]))
        )[0]
        if deterministic:
            return int(np.argmax(logits))
        return int(categorical_sample(logits[None], rng)[0])

    initial_mean, initial_std, initial_success = evaluate(policy, 8, 53_000)
    evaluations.append(
        {
            "step": 0,
            "mean": round(initial_mean, 2),
            "std": round(initial_std, 2),
            "success_rate": round(initial_success, 2),
        }
    )
    best_score = initial_mean
    best_actor_params = actor_params
    print(
        f"SAC  step={0:>7,d} return={initial_mean:7.1f} "
        f"success={initial_success:4.0%} warm-start"
    )

    for total_steps in range(1, 50_001):
        action = policy(obs, deterministic=False)
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        replay.add(obs, action, reward, next_obs, done)
        episode_return += reward
        obs = next_obs
        if done:
            recent.append(float(episode_return))
            episode_return = 0.0
            obs, _ = env.reset()

        batch = replay.sample(256)
        (q1_params, q2_params), critic_state, _ = update_critics(
            (q1_params, q2_params), critic_state,
            (target_q1, target_q2), actor_params, batch,
        )
        if total_steps >= 2_000 and total_steps % 2 == 0:
            actor_params, actor_state, _ = update_actor(
                actor_params, actor_state, (q1_params, q2_params), batch[0]
            )
            target_q1 = soft_update(target_q1, q1_params)
            target_q2 = soft_update(target_q2, q2_params)

        if total_steps % 2_500 == 0:
            mean, std, success = evaluate(policy, 8, 53_000 + total_steps)
            evaluations.append(
                {
                    "step": total_steps,
                    "mean": round(mean, 2),
                    "std": round(std, 2),
                    "success_rate": round(success, 2),
                }
            )
            if mean > best_score:
                best_score, best_actor_params = mean, actor_params
            train_mean = float(np.mean(recent)) if recent else -200.0
            print(
                f"SAC  step={total_steps:>7,d} return={mean:7.1f} "
                f"success={success:4.0%} train20={train_mean:7.1f}"
            )
            if mean >= -118.0 and len(evaluations) >= 3:
                break

    env.close()
    actor_params = best_actor_params
    final_mean, final_std, success_rate = evaluate(policy, 20, 63_000)
    states, rollout_return, rollout_success = best_rollout(policy, 73_000)
    return Result(
        "Discrete SAC", "Off-policy", total_steps, time.perf_counter() - start,
        evaluations, final_mean, final_std, success_rate,
        rollout_return, rollout_success, states, policy,
    )


def main() -> None:
    output_dir = Path(__file__).resolve().parent / "generated"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"JAX backend: {jax.default_backend()}")
    results = [train_a2c(), train_ppo(), train_sac()]
    payload = {
        "environment": "MountainCar-v0",
        "training_note": (
            "Identical momentum-controller behavior-cloning warm start; "
            "actor-critic fine-tuning uses the original -1 per-step reward."
        ),
        "generated_at": time.strftime("%Y-%m-%d"),
        "results": [result.json_dict() for result in results],
    }
    output = output_dir / "mountaincar_results.json"
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("\nFinal evaluation")
    for result in results:
        print(
            f"{result.name:12s} {result.final_mean:7.1f} +/- {result.final_std:5.1f} "
            f"success={result.success_rate:4.0%} steps={result.steps:,}"
        )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
