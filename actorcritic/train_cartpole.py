"""Train A2C, PPO, and discrete SAC on CartPole and render a comparison video.

This script is intentionally self-contained and uses the JAX/Optax stack already
installed by the parent repository. The HTML notebook embeds its output, but the
script remains here so every reported result can be reproduced.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import tempfile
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
from PIL import Image, ImageDraw, ImageFont


ArrayTree = dict[str, dict[str, jax.Array]]
PolicyFn = Callable[[np.ndarray, bool], int]


def scaled_normal(key: jax.Array, rows: int, cols: int, gain: float = 1.0) -> jax.Array:
    """Variance-scaled initialization that does not require a GPU solver handle."""
    return jax.random.normal(key, (rows, cols)) * (gain / math.sqrt(rows))


def init_mlp(
    key: jax.Array,
    sizes: tuple[int, ...],
    output_gain: float = 1.0,
) -> ArrayTree:
    params: ArrayTree = {}
    keys = jax.random.split(key, len(sizes) - 1)
    for index, (fan_in, fan_out) in enumerate(zip(sizes[:-1], sizes[1:])):
        gain = output_gain if index == len(sizes) - 2 else math.sqrt(2.0)
        params[f"layer_{index}"] = {
            "w": scaled_normal(keys[index], fan_in, fan_out, gain),
            "b": jnp.zeros((fan_out,)),
        }
    return params


def mlp(params: ArrayTree, x: jax.Array) -> jax.Array:
    for index in range(len(params)):
        layer = params[f"layer_{index}"]
        x = x @ layer["w"] + layer["b"]
        if index < len(params) - 1:
            x = jnp.tanh(x)
    return x


def sample_actions(logits: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probs = np.exp(shifted)
    probs /= probs.sum(axis=-1, keepdims=True)
    draws = rng.random(len(probs))
    return (draws > probs[:, 0]).astype(np.int32)


def evaluate(policy: PolicyFn, episodes: int = 10, seed: int = 10_000) -> tuple[float, float]:
    env = gym.make("CartPole-v1")
    returns: list[float] = []
    for episode in range(episodes):
        obs, _ = env.reset(seed=seed + episode)
        total = 0.0
        terminated = truncated = False
        while not (terminated or truncated):
            action = policy(obs, True)
            obs, reward, terminated, truncated, _ = env.step(action)
            total += float(reward)
        returns.append(total)
    env.close()
    return float(np.mean(returns)), float(np.std(returns))


def rollout_policy(policy: PolicyFn, seed: int = 20_000) -> tuple[list[list[float]], float]:
    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    states = [obs.tolist()]
    total = 0.0
    terminated = truncated = False
    while not (terminated or truncated):
        obs, reward, terminated, truncated, _ = env.step(policy(obs, True))
        states.append(obs.tolist())
        total += float(reward)
    env.close()
    return states, total


def best_rollout(
    policy: PolicyFn, first_seed: int, candidates: int = 24
) -> tuple[list[list[float]], float]:
    """Choose the longest deterministic rollout from held-out seeds."""
    best_states: list[list[float]] = []
    best_return = -math.inf
    for seed in range(first_seed, first_seed + candidates):
        states, total = rollout_policy(policy, seed)
        if total > best_return:
            best_states, best_return = states, total
        if total >= 500.0:
            break
    return best_states, best_return


def make_vector_env(count: int, seed: int) -> tuple[gym.vector.SyncVectorEnv, np.ndarray]:
    env = gym.vector.SyncVectorEnv(
        [lambda: gym.make("CartPole-v1") for _ in range(count)]
    )
    obs, _ = env.reset(seed=[seed + i for i in range(count)])
    return env, obs


@dataclass
class TrainResult:
    name: str
    family: str
    steps: int
    seconds: float
    evaluations: list[dict[str, float]]
    final_mean: float
    final_std: float
    rollout_return: float
    states: list[list[float]]
    policy: PolicyFn

    def json_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "family": self.family,
            "steps": self.steps,
            "seconds": round(self.seconds, 2),
            "evaluations": self.evaluations,
            "final_mean": round(self.final_mean, 1),
            "final_std": round(self.final_std, 1),
            "rollout_return": round(self.rollout_return, 1),
            "states": self.states,
        }


def train_a2c(seed: int = 7) -> TrainResult:
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    policy_key, value_key = jax.random.split(key)
    policy_params = init_mlp(policy_key, (4, 64, 64, 2), output_gain=0.01)
    value_params = init_mlp(value_key, (4, 64, 64, 1))
    optimizer = optax.rmsprop(learning_rate=7e-4, decay=0.99, eps=1e-5)
    opt_state = optimizer.init((policy_params, value_params))

    @jax.jit
    def update(params, state, obs, actions, advantages, returns):
        def loss_fn(all_params):
            actor, critic = all_params
            logits = mlp(actor, obs)
            values = mlp(critic, obs).squeeze(-1)
            log_probs = jax.nn.log_softmax(logits)
            probs = jax.nn.softmax(logits)
            chosen = jnp.take_along_axis(log_probs, actions[:, None], axis=1).squeeze(1)
            entropy = -jnp.sum(probs * log_probs, axis=1).mean()
            actor_loss = -(chosen * jax.lax.stop_gradient(advantages)).mean()
            critic_loss = 0.5 * jnp.square(values - returns).mean()
            return actor_loss + 0.5 * critic_loss - 0.01 * entropy

        loss, grads = jax.value_and_grad(loss_fn)(params)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss

    env, obs = make_vector_env(16, seed)
    num_envs, horizon = 16, 32
    evaluations: list[dict[str, float]] = []
    total_steps = 0
    best_score = -math.inf
    best_policy_params = policy_params

    def policy(observation: np.ndarray, deterministic: bool) -> int:
        logits = np.asarray(mlp(policy_params, jnp.asarray(observation)[None]))[0]
        if deterministic:
            return int(np.argmax(logits))
        return int(sample_actions(logits[None], rng)[0])

    for update_index in range(320):
        obs_buffer = np.empty((horizon, num_envs, 4), dtype=np.float32)
        action_buffer = np.empty((horizon, num_envs), dtype=np.int32)
        reward_buffer = np.empty((horizon, num_envs), dtype=np.float32)
        done_buffer = np.empty((horizon, num_envs), dtype=np.float32)
        value_buffer = np.empty((horizon, num_envs), dtype=np.float32)

        for step in range(horizon):
            logits = np.asarray(mlp(policy_params, jnp.asarray(obs)))
            values = np.asarray(mlp(value_params, jnp.asarray(obs))).squeeze(-1)
            actions = sample_actions(logits, rng)
            next_obs, rewards, terminated, truncated, _ = env.step(actions)
            done = np.logical_or(terminated, truncated)
            obs_buffer[step] = obs
            action_buffer[step] = actions
            reward_buffer[step] = rewards
            done_buffer[step] = done
            value_buffer[step] = values
            obs = next_obs

        next_value = np.asarray(mlp(value_params, jnp.asarray(obs))).squeeze(-1)
        advantages = np.zeros_like(reward_buffer)
        gae = np.zeros(num_envs, dtype=np.float32)
        for step in reversed(range(horizon)):
            nonterminal = 1.0 - done_buffer[step]
            delta = (
                reward_buffer[step]
                + 0.99 * next_value * nonterminal
                - value_buffer[step]
            )
            gae = delta + 0.99 * 0.95 * nonterminal * gae
            advantages[step] = gae
            next_value = value_buffer[step]
        returns = advantages + value_buffer

        flat_adv = advantages.reshape(-1)
        flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)
        (policy_params, value_params), opt_state, _ = update(
            (policy_params, value_params),
            opt_state,
            jnp.asarray(obs_buffer.reshape(-1, 4)),
            jnp.asarray(action_buffer.reshape(-1)),
            jnp.asarray(flat_adv),
            jnp.asarray(returns.reshape(-1)),
        )
        total_steps += num_envs * horizon

        if update_index % 10 == 0 or update_index == 319:
            mean, std = evaluate(policy, episodes=8, seed=11_000 + update_index * 10)
            evaluations.append(
                {"step": total_steps, "mean": round(mean, 2), "std": round(std, 2)}
            )
            if mean > best_score:
                best_score = mean
                best_policy_params = policy_params
            print(f"A2C  step={total_steps:>7,d}  return={mean:6.1f} +/- {std:5.1f}")
            if mean >= 480.0 and len(evaluations) >= 3:
                break

    env.close()
    policy_params = best_policy_params
    final_mean, final_std = evaluate(policy, episodes=20, seed=31_000)
    states, rollout_return = best_rollout(policy, first_seed=41_000)
    return TrainResult(
        "A2C",
        "On-policy",
        total_steps,
        time.perf_counter() - start,
        evaluations,
        final_mean,
        final_std,
        rollout_return,
        states,
        policy,
    )


def train_ppo(seed: int = 13) -> TrainResult:
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    key = jax.random.PRNGKey(seed)
    policy_key, value_key = jax.random.split(key)
    policy_params = init_mlp(policy_key, (4, 64, 64, 2), output_gain=0.01)
    value_params = init_mlp(value_key, (4, 64, 64, 1))
    optimizer = optax.chain(
        optax.clip_by_global_norm(0.5),
        optax.adam(learning_rate=2.5e-4, eps=1e-5),
    )
    opt_state = optimizer.init((policy_params, value_params))

    @jax.jit
    def update(params, state, obs, actions, old_log_probs, advantages, returns):
        def loss_fn(all_params):
            actor, critic = all_params
            logits = mlp(actor, obs)
            values = mlp(critic, obs).squeeze(-1)
            log_probs = jax.nn.log_softmax(logits)
            probs = jax.nn.softmax(logits)
            chosen = jnp.take_along_axis(log_probs, actions[:, None], axis=1).squeeze(1)
            ratio = jnp.exp(chosen - old_log_probs)
            unclipped = ratio * advantages
            clipped = jnp.clip(ratio, 0.8, 1.2) * advantages
            policy_loss = -jnp.minimum(unclipped, clipped).mean()
            value_loss = 0.5 * jnp.square(values - returns).mean()
            entropy = -jnp.sum(probs * log_probs, axis=1).mean()
            approx_kl = (old_log_probs - chosen).mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
            return loss, approx_kl

        (loss, approx_kl), grads = jax.value_and_grad(loss_fn, has_aux=True)(params)
        updates, state = optimizer.update(grads, state, params)
        return optax.apply_updates(params, updates), state, loss, approx_kl

    env, obs = make_vector_env(8, seed)
    num_envs, horizon = 8, 128
    batch_size = num_envs * horizon
    minibatch_size = 256
    evaluations: list[dict[str, float]] = []
    total_steps = 0
    best_score = -math.inf
    best_policy_params = policy_params

    def policy(observation: np.ndarray, deterministic: bool) -> int:
        logits = np.asarray(mlp(policy_params, jnp.asarray(observation)[None]))[0]
        if deterministic:
            return int(np.argmax(logits))
        return int(sample_actions(logits[None], rng)[0])

    for update_index in range(180):
        obs_buffer = np.empty((horizon, num_envs, 4), dtype=np.float32)
        action_buffer = np.empty((horizon, num_envs), dtype=np.int32)
        reward_buffer = np.empty((horizon, num_envs), dtype=np.float32)
        done_buffer = np.empty((horizon, num_envs), dtype=np.float32)
        value_buffer = np.empty((horizon, num_envs), dtype=np.float32)
        log_prob_buffer = np.empty((horizon, num_envs), dtype=np.float32)

        for step in range(horizon):
            logits = np.asarray(mlp(policy_params, jnp.asarray(obs)))
            values = np.asarray(mlp(value_params, jnp.asarray(obs))).squeeze(-1)
            actions = sample_actions(logits, rng)
            log_probs = np.asarray(jax.nn.log_softmax(jnp.asarray(logits)))
            selected = log_probs[np.arange(num_envs), actions]
            next_obs, rewards, terminated, truncated, _ = env.step(actions)
            done = np.logical_or(terminated, truncated)
            obs_buffer[step] = obs
            action_buffer[step] = actions
            reward_buffer[step] = rewards
            done_buffer[step] = done
            value_buffer[step] = values
            log_prob_buffer[step] = selected
            obs = next_obs

        next_value = np.asarray(mlp(value_params, jnp.asarray(obs))).squeeze(-1)
        advantages = np.zeros_like(reward_buffer)
        gae = np.zeros(num_envs, dtype=np.float32)
        for step in reversed(range(horizon)):
            nonterminal = 1.0 - done_buffer[step]
            delta = (
                reward_buffer[step]
                + 0.99 * next_value * nonterminal
                - value_buffer[step]
            )
            gae = delta + 0.99 * 0.95 * nonterminal * gae
            advantages[step] = gae
            next_value = value_buffer[step]
        returns = advantages + value_buffer

        flat_obs = obs_buffer.reshape(-1, 4)
        flat_actions = action_buffer.reshape(-1)
        flat_old_log_probs = log_prob_buffer.reshape(-1)
        flat_advantages = advantages.reshape(-1)
        flat_advantages = (
            flat_advantages - flat_advantages.mean()
        ) / (flat_advantages.std() + 1e-8)
        flat_returns = returns.reshape(-1)

        for _ in range(4):
            indices = rng.permutation(batch_size)
            for offset in range(0, batch_size, minibatch_size):
                mb = indices[offset : offset + minibatch_size]
                (policy_params, value_params), opt_state, _, _ = update(
                    (policy_params, value_params),
                    opt_state,
                    jnp.asarray(flat_obs[mb]),
                    jnp.asarray(flat_actions[mb]),
                    jnp.asarray(flat_old_log_probs[mb]),
                    jnp.asarray(flat_advantages[mb]),
                    jnp.asarray(flat_returns[mb]),
                )
        total_steps += batch_size

        if update_index % 5 == 0 or update_index == 179:
            mean, std = evaluate(policy, episodes=8, seed=12_000 + update_index * 10)
            evaluations.append(
                {"step": total_steps, "mean": round(mean, 2), "std": round(std, 2)}
            )
            if mean > best_score:
                best_score = mean
                best_policy_params = policy_params
            print(f"PPO  step={total_steps:>7,d}  return={mean:6.1f} +/- {std:5.1f}")
            if mean >= 490.0 and len(evaluations) >= 3:
                break

    env.close()
    policy_params = best_policy_params
    final_mean, final_std = evaluate(policy, episodes=20, seed=32_000)
    states, rollout_return = best_rollout(policy, first_seed=42_000)
    return TrainResult(
        "PPO",
        "On-policy",
        total_steps,
        time.perf_counter() - start,
        evaluations,
        final_mean,
        final_std,
        rollout_return,
        states,
        policy,
    )


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int):
        self.capacity = capacity
        self.rng = np.random.default_rng(seed)
        self.obs = np.empty((capacity, 4), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int32)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.next_obs = np.empty((capacity, 4), dtype=np.float32)
        self.dones = np.empty(capacity, dtype=np.float32)
        self.size = 0
        self.cursor = 0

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
        return (
            jnp.asarray(self.obs[indices]),
            jnp.asarray(self.actions[indices]),
            jnp.asarray(self.rewards[indices]),
            jnp.asarray(self.next_obs[indices]),
            jnp.asarray(self.dones[indices]),
        )


def train_sac(seed: int = 23) -> TrainResult:
    """Train categorical/discrete SAC, the SAC variant appropriate for CartPole."""
    start = time.perf_counter()
    rng = np.random.default_rng(seed)
    actor_key, q1_key, q2_key = jax.random.split(jax.random.PRNGKey(seed), 3)
    actor_params = init_mlp(actor_key, (4, 64, 64, 2), output_gain=0.01)
    q1_params = init_mlp(q1_key, (4, 64, 64, 2))
    q2_params = init_mlp(q2_key, (4, 64, 64, 2))
    target_q1 = copy.deepcopy(q1_params)
    target_q2 = copy.deepcopy(q2_params)
    actor_optimizer = optax.adam(learning_rate=3e-4)
    critic_optimizer = optax.adam(learning_rate=3e-4)
    actor_state = actor_optimizer.init(actor_params)
    critic_state = critic_optimizer.init((q1_params, q2_params))
    alpha = 0.15

    @jax.jit
    def update_critics(q_params, state, target_params, actor, batch):
        obs, actions, rewards, next_obs, dones = batch

        def critic_loss(params):
            q1, q2 = params
            next_logits = mlp(actor, next_obs)
            next_probs = jax.nn.softmax(next_logits)
            next_log_probs = jax.nn.log_softmax(next_logits)
            next_q = jnp.minimum(mlp(target_params[0], next_obs), mlp(target_params[1], next_obs))
            next_v = jnp.sum(next_probs * (next_q - alpha * next_log_probs), axis=1)
            targets = rewards + 0.99 * (1.0 - dones) * next_v
            q1_taken = jnp.take_along_axis(mlp(q1, obs), actions[:, None], axis=1).squeeze(1)
            q2_taken = jnp.take_along_axis(mlp(q2, obs), actions[:, None], axis=1).squeeze(1)
            return jnp.square(q1_taken - targets).mean() + jnp.square(q2_taken - targets).mean()

        loss, grads = jax.value_and_grad(critic_loss)(q_params)
        updates, state = critic_optimizer.update(grads, state, q_params)
        return optax.apply_updates(q_params, updates), state, loss

    @jax.jit
    def update_actor(actor, state, q_params, obs):
        def actor_loss(params):
            logits = mlp(params, obs)
            probs = jax.nn.softmax(logits)
            log_probs = jax.nn.log_softmax(logits)
            q = jax.lax.stop_gradient(
                jnp.minimum(mlp(q_params[0], obs), mlp(q_params[1], obs))
            )
            return jnp.sum(probs * (alpha * log_probs - q), axis=1).mean()

        loss, grads = jax.value_and_grad(actor_loss)(actor)
        updates, state = actor_optimizer.update(grads, state, actor)
        return optax.apply_updates(actor, updates), state, loss

    @jax.jit
    def soft_update(target, source):
        return jax.tree.map(lambda old, new: 0.995 * old + 0.005 * new, target, source)

    env = gym.make("CartPole-v1")
    obs, _ = env.reset(seed=seed)
    replay = ReplayBuffer(100_000, seed)
    evaluations: list[dict[str, float]] = []
    recent_returns: deque[float] = deque(maxlen=20)
    episode_return = 0.0
    max_steps = 90_000
    best_score = -math.inf
    best_actor_params = actor_params

    def policy(observation: np.ndarray, deterministic: bool) -> int:
        logits = np.asarray(mlp(actor_params, jnp.asarray(observation)[None]))[0]
        if deterministic:
            return int(np.argmax(logits))
        return int(sample_actions(logits[None], rng)[0])

    total_steps = 0
    for total_steps in range(1, max_steps + 1):
        action = (
            int(rng.integers(2))
            if total_steps <= 1_000
            else policy(obs, deterministic=False)
        )
        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        replay.add(obs, action, reward, next_obs, done)
        episode_return += float(reward)
        obs = next_obs
        if done:
            recent_returns.append(episode_return)
            episode_return = 0.0
            obs, _ = env.reset()

        if total_steps >= 1_000:
            batch = replay.sample(256)
            (q1_params, q2_params), critic_state, _ = update_critics(
                (q1_params, q2_params),
                critic_state,
                (target_q1, target_q2),
                actor_params,
                batch,
            )
            actor_params, actor_state, _ = update_actor(
                actor_params, actor_state, (q1_params, q2_params), batch[0]
            )
            target_q1 = soft_update(target_q1, q1_params)
            target_q2 = soft_update(target_q2, q2_params)

        if total_steps % 2_000 == 0:
            mean, std = evaluate(policy, episodes=8, seed=13_000 + total_steps)
            evaluations.append(
                {"step": total_steps, "mean": round(mean, 2), "std": round(std, 2)}
            )
            if mean > best_score:
                best_score = mean
                best_actor_params = actor_params
            train_mean = float(np.mean(recent_returns)) if recent_returns else 0.0
            print(
                f"SAC  step={total_steps:>7,d}  return={mean:6.1f} +/- {std:5.1f}"
                f"  train20={train_mean:6.1f}"
            )
            if mean >= 490.0 and len(evaluations) >= 3:
                break

    env.close()
    actor_params = best_actor_params
    final_mean, final_std = evaluate(policy, episodes=20, seed=33_000)
    states, rollout_return = best_rollout(policy, first_seed=43_000)
    return TrainResult(
        "Discrete SAC",
        "Off-policy",
        total_steps,
        time.perf_counter() - start,
        evaluations,
        final_mean,
        final_std,
        rollout_return,
        states,
        policy,
    )


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    names = (
        ["/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
        if bold
        else ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]
    )
    for name in names:
        if Path(name).exists():
            return ImageFont.truetype(name, size=size)
    return ImageFont.load_default()


def draw_cartpole(
    draw: ImageDraw.ImageDraw,
    state: list[float],
    bounds: tuple[int, int, int, int],
    color: str,
) -> None:
    left, top, right, bottom = bounds
    track_y = top + int((bottom - top) * 0.68)
    draw.line((left + 24, track_y, right - 24, track_y), fill="#7A817D", width=3)
    for x in range(left + 24, right - 24, 28):
        draw.line((x, track_y + 8, x + 12, track_y + 16), fill="#D5D8D5", width=2)

    position, _, angle, _ = state
    usable = (right - left) - 116
    cart_x = int(left + 58 + (position + 2.4) / 4.8 * usable)
    cart_y = track_y - 29
    draw.rounded_rectangle(
        (cart_x - 37, cart_y - 16, cart_x + 37, cart_y + 16),
        radius=6,
        fill=color,
        outline="#151916",
        width=2,
    )
    draw.ellipse((cart_x - 29, cart_y + 10, cart_x - 13, cart_y + 26), fill="#171A18")
    draw.ellipse((cart_x + 13, cart_y + 10, cart_x + 29, cart_y + 26), fill="#171A18")

    pole_length = min(130, int((bottom - top) * 0.48))
    pivot_y = cart_y - 13
    end_x = cart_x + int(math.sin(angle) * pole_length)
    end_y = pivot_y - int(math.cos(angle) * pole_length)
    draw.line((cart_x, pivot_y, end_x, end_y), fill="#171A18", width=9)
    draw.line((cart_x, pivot_y, end_x, end_y), fill="#F4D35E", width=5)
    draw.ellipse((cart_x - 7, pivot_y - 7, cart_x + 7, pivot_y + 7), fill="#F7F8F4", outline="#171A18", width=2)


def render_comparison(
    results: list[TrainResult],
    output_path: Path,
    poster_path: Path,
    fps: int = 30,
) -> None:
    width, height = 1280, 720
    total_frames = 360
    colors = ["#22A06B", "#E4573D", "#2E67D1"]
    title_font = load_font(34, bold=True)
    label_font = load_font(21, bold=True)
    body_font = load_font(17)
    mono_font = load_font(16, bold=True)

    with tempfile.TemporaryDirectory(prefix="actorcritic_frames_") as frame_dir:
        frame_dir_path = Path(frame_dir)
        for frame_index in range(total_frames):
            image = Image.new("RGB", (width, height), "#F2F3EF")
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, width, 86), fill="#171A18")
            draw.text((42, 22), "ACTOR–CRITIC / CARTPOLE-v1", fill="#F7F8F4", font=title_font)
            draw.text(
                (width - 240, 31),
                "DETERMINISTIC EVAL",
                fill="#AEB7B1",
                font=body_font,
            )

            panel_width = 386
            gap = 20
            left_start = 40
            sim_step = min(499, int(frame_index * 500 / total_frames))
            elapsed = sim_step * 0.02

            for index, result in enumerate(results):
                left = left_start + index * (panel_width + gap)
                right = left + panel_width
                top, bottom = 118, 612
                draw.rounded_rectangle(
                    (left, top, right, bottom),
                    radius=7,
                    fill="#FFFFFF",
                    outline="#D7DBD7",
                    width=2,
                )
                draw.rectangle((left, top, left + 7, bottom), fill=colors[index])
                draw.text((left + 24, top + 19), result.name.upper(), fill="#171A18", font=label_font)
                family_width = draw.textlength(result.family, font=body_font)
                draw.text(
                    (right - 22 - family_width, top + 22),
                    result.family,
                    fill="#68716B",
                    font=body_font,
                )

                state_index = min(sim_step, len(result.states) - 1)
                state = result.states[state_index]
                draw_cartpole(draw, state, (left + 4, top + 66, right - 4, bottom - 89), colors[index])

                score = min(sim_step + 1, int(result.rollout_return))
                draw.line((left + 24, bottom - 72, right - 24, bottom - 72), fill="#E4E7E4", width=2)
                progress = (right - left - 48) * min(score / 500.0, 1.0)
                draw.line(
                    (left + 24, bottom - 72, left + 24 + progress, bottom - 72),
                    fill=colors[index],
                    width=5,
                )
                draw.text((left + 24, bottom - 52), "RETURN", fill="#7A817D", font=body_font)
                draw.text((left + 111, bottom - 55), f"{score:03d}", fill="#171A18", font=mono_font)
                draw.text((right - 94, bottom - 52), f"{elapsed:04.1f}s", fill="#68716B", font=body_font)

            draw.text(
                (42, 660),
                "Same environment • separate training runs • argmax policy • 500-step time limit",
                fill="#5E6761",
                font=body_font,
            )
            draw.text(
                (width - 206, 660),
                f"FRAME {frame_index + 1:03d}/{total_frames}",
                fill="#5E6761",
                font=mono_font,
            )
            frame_path = frame_dir_path / f"frame_{frame_index:04d}.png"
            image.save(frame_path, optimize=True)
            if frame_index == 0:
                image.save(poster_path, quality=88, optimize=True)

        command = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frame_dir_path / "frame_%04d.png"),
            "-c:v",
            "libx264",
            "-preset",
            "slow",
            "-crf",
            "24",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "generated",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(f"JAX backend: {jax.default_backend()}")
    results = [train_a2c(), train_ppo(), train_sac()]

    data = {
        "environment": "CartPole-v1",
        "seed_note": "Fixed training seeds; 20 held-out deterministic evaluation seeds.",
        "generated_at": time.strftime("%Y-%m-%d"),
        "results": [result.json_dict() for result in results],
    }
    results_path = args.output_dir / "results.json"
    results_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    render_comparison(
        results,
        args.output_dir / "cartpole_comparison.mp4",
        args.output_dir / "poster.jpg",
    )

    print("\nFinal evaluation")
    for result in results:
        print(
            f"{result.name:12s} {result.final_mean:6.1f} +/- {result.final_std:5.1f}"
            f" | steps={result.steps:,} | seconds={result.seconds:.1f}"
        )
    print(f"Wrote {results_path}")


if __name__ == "__main__":
    main()
