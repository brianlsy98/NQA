"""Noise-conditioned Q-Adjoint Anchoring (NQA).

Critic learning: Noise-conditioned chunk Q and an expectile Z critic over policy prefixes.
Policy learning: BC flow matching and straight-path adjoint anchoring using Z gradients;
    flow_steps sets backward-adjoint steps.
Horizons: horizon_length controls the critic chunk and backup; policy_execution_horizon
    independently controls policy output length.
Action sampling: Draw actions directly from the one-step policy without critic-based selection.
Implementation: Standalone agent with local loss, update, sampling, and initialization methods.
"""

import copy
from functools import partial
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, Value


def sg(x):
    return jax.lax.stop_gradient(x)


class NQAAgent(flax.struct.PyTreeNode):
    """Noise-conditioned Q-Adjoint Anchoring."""

    # Agent state.
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    # Loss helpers.

    @staticmethod
    def expectile_loss(adv, diff, expectile, power=2):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**power)

    # Critic learning.

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic learning loss and diagnostics."""
        batch_action_chunks = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))  # (B, action_dim * horizon_length)
        batch_actions       = batch["actions"][..., :self.config["policy_execution_horizon"], :]
        batch_actions       = jnp.reshape(batch_actions, (batch_actions.shape[0], -1))  # (B, action_dim * policy_execution_horizon)
        noise_rng, rng = jax.random.split(rng, 2)
        next_actions, noises = self._sample_actions_with_noise(batch['next_observations'][..., -1, :], noise_rng)

        # Q
        next_zs = self.network.select('critic_z')(batch['next_observations'][..., -1, :], next_actions)
        next_z = next_zs.mean(axis=0)

        target_q = batch['rewards'][..., -1] + \
            (self.config['discount'] ** self.config["horizon_length"]) * batch['masks'][..., -1] * next_z

        q = self.network.select('critic')(
            batch['observations'], jnp.concatenate((batch_action_chunks, noises), axis=-1), params=grad_params
        )
        critic_loss = (jnp.square(q - target_q) * batch['valid'][..., -1]).mean()

        # Z
        z = self.network.select('critic_z')(batch['observations'], batch_actions, params=grad_params)
        n_rng, rng = jax.random.split(rng)
        n = jax.random.normal(n_rng, batch_actions.shape)
        target_zs = self.network.select('target_critic')(
            batch['observations'], jnp.concatenate((batch_action_chunks, n), axis=-1)
        )
        target_z = target_zs.mean(axis=0)
        critic_z_loss = self.expectile_loss(target_z - z, target_z - z, expectile=self.config["expectile"]).mean()

        total_loss = critic_loss + critic_z_loss
        return total_loss, {
            'critic_loss': critic_loss,
            'critic_z_loss': critic_z_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
            'z_mean': z.mean(),
            'z_max': z.max(),
            'z_min': z.min(),
        }

    # Policy learning.

    @partial(jax.jit)
    def adjoint_backwards(self, obs, xs, ts, terminal_adjoint):
        h = 1.0 / self.config["flow_steps"]
        adjoint = terminal_adjoint
        adjoints = []

        for i in reversed(range(self.config["flow_steps"])):
            t_next = ts[i] + h

            def base_drift(at):
                return 2.0 * self.network.select("actor_bc_flow")(obs, at, t_next) - at / t_next

            adjoint = adjoint + h * jax.vjp(base_drift, xs[i])[1](adjoint)[0]
            adjoints.append(adjoint)

        return jnp.stack(list(reversed(adjoints)), axis=0)


    def actor_loss(self, batch, grad_params, rng):
        """Compute the policy learning loss and diagnostics."""
        batch_actions = batch["actions"][..., :self.config["policy_execution_horizon"], :]
        batch_actions = jnp.reshape(batch_actions, (batch_actions.shape[0], -1))  # (B, action_dim * policy_execution_horizon)

        batch_size, action_dim = batch_actions.shape
        rng, x_rng, t_rng, noise_rng = jax.random.split(rng, 4)

        # BC flow-matching loss.
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch_actions
        t   = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_bc_flow')(batch['observations'], x_t, t, params=grad_params)
        bc_flow_loss = jnp.mean(jnp.square(pred - vel).mean(axis=-1) * batch["valid"][..., -1])

        # Adjoint-matching
        # Action Sampling
        noise = jax.random.normal(noise_rng, (batch_size, action_dim))
        action = self.network.select("actor_one_step")(batch["observations"], noise, params=grad_params)
        action = jnp.clip(action, -1, 1)

        # Compute the adjoint states
        h = 1.0 / self.config["flow_steps"]
        ts = jnp.array([i * h * jnp.ones_like(noise[..., :1]) for i in range(self.config["flow_steps"])])
        ats = jnp.array([noise + h * (sg(action) - noise) * i for i in range(self.config["flow_steps"])])

        # Compute the critic's action gradient as the adjoint state initialization
        value_func = lambda s, a: (self.network.select("critic_z")(s, a).mean(axis=0)).sum()
        grad_fn = jax.grad(value_func, argnums=1)

        adj = -grad_fn(batch['observations'], sg(action)) * self.config["inv_temp"]
        info = { "adj_max": jnp.abs(adj).max(), "adj_std": jnp.abs(adj).std(), "adj_mean": jnp.abs(adj).mean(), }

        adjs = self.adjoint_backwards(batch["observations"], ats, ts, adj)
        sigmas = jnp.sqrt(2 * (1 - ts + h) / (ts + h))

        observations = jnp.repeat(batch["observations"][None], self.config["flow_steps"], axis=0)

        v_target = self.network.select("actor_bc_flow")(observations, ats, ts)
        if self.config["tr_bound"] == -1:
            v_target -= sigmas**2 * adjs / 2
        else:
            v_target -= jnp.clip(sigmas**2 * adjs / 2, -self.config["tr_bound"], self.config["tr_bound"])

        # Compute the adjoint matching loss
        adj_loss = jnp.sum(jnp.square((action - noise) - v_target), axis=-1)
        adj_loss = jnp.mean(jnp.sum(adj_loss, axis=0))

        actor_loss = bc_flow_loss + adj_loss

        return actor_loss, {'bc_flow_loss': bc_flow_loss, "adj_loss": adj_loss, **info}

    # Optimization.

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Combine the enabled critic and policy losses with logging metrics."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, critic_rng = jax.random.split(rng, 3)

        critic_loss, critic_info = self.critic_loss(batch, grad_params, critic_rng)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = critic_loss + actor_loss
        return loss, info

    def target_update(self, network, module_name):
        """Update the selected target network using Polyak averaging."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @staticmethod
    def _update(agent, batch):
        """Apply one optimization step and update target networks."""
        new_rng, rng = jax.random.split(agent.rng)

        def loss_fn(grad_params):
            return agent.total_loss(batch, grad_params, rng=rng)

        new_network, info = agent.network.apply_loss_fn(loss_fn=loss_fn)
        agent.target_update(new_network, 'critic')

        return agent.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update(self, batch):
        """Update the agent from one training batch."""
        return self._update(self, batch)

    @jax.jit
    def batch_update(self, batch):
        """Update the agent over a sequence of batches and average metrics."""
        agent, infos = jax.lax.scan(self._update, self, batch)
        return agent, jax.tree_util.tree_map(lambda x: x.mean(), infos)

    # Action sampling.

    def _sample_actions_with_noise(self, observations, rng):
        """Draw one policy sample and retain its noise for critic conditioning."""
        noises = jax.random.normal(rng, observations.shape[:-len(self.config['ob_dims'])] +
                                   (self.config['action_dim'],))
        actions = self.network.select('actor_one_step')(observations, noises)
        return jnp.clip(actions, -1, 1), noises

    @jax.jit
    def sample_actions(
        self,
        observations,
        rng,
    ):
        """Draw actions directly from the one-step policy."""
        return self._sample_actions_with_noise(observations, rng)[0]

    # Initialization.

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create networks, optimizer state, and the agent configuration."""
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape
        action_chunks = jnp.concatenate([ex_actions] * config["horizon_length"], axis=-1)
        actions = jnp.concatenate([ex_actions] * config["policy_execution_horizon"], axis=-1)
        action_dim = actions.shape[-1]

        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=config['num_qs'],
        )
        critic_z_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=config['num_zs'],
        )
        actor_bc_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            layer_norm=config['actor_layer_norm'],
            action_dim=action_dim,
        )
        actor_one_step_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            layer_norm=config['actor_layer_norm'],
            action_dim=action_dim,
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, jnp.concatenate((action_chunks, actions), axis=-1))),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, jnp.concatenate((action_chunks, actions), axis=-1))),
            critic_z=(critic_z_def, (ex_observations, actions)),
            actor_bc_flow=(actor_bc_flow_def, (ex_observations, actions, ex_times)),
            actor_one_step=(actor_one_step_def, (ex_observations, actions, None)),
        )

        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)

        network_tx = optax.adam(learning_rate=config["lr"])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_critic'] = params['modules_critic']

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


# Configuration.

def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='nqa',  # Agent registry name.
            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation shape; inferred during creation.
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension; inferred during creation.

            # Common hyperparamters
            lr=3e-4,  # Learning rate.
            batch_size=256,  # Training batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Policy network hidden dimensions.
            actor_layer_norm=False,  # Whether to use layer normalization in the policy.
            value_hidden_dims=(512, 512, 512, 512),  # Critic network hidden dimensions.
            value_layer_norm=True,  # Whether to use layer normalization in the critic.
            discount=0.99,  # Reward discount factor.
            tau=0.005,  # Target-network update rate.

            # Noise-conditioned Q-chunking hyperparameters
            horizon_length=5,  # Critic backup horizon; overridden by main.py.
            num_qs=2,  # Number of Q-critic ensemble members.
            num_zs=2,  # Number of Z-critic ensemble members.
            expectile=0.9,  # Expectile for auxiliary value regression.

            # Proximal Adjoint Matching hyperparameters
            flow_steps=10,  # Flow-integration or backward-adjoint steps; see the policy overview.
            tr_bound=2.0,  # Bound on the adjoint correction; -1 disables clipping.

            # Main hyperparameters
            policy_execution_horizon=1,  # Number of actions produced for execution per policy call.
            inv_temp=0.3,  # Inverse temperature scaling critic-gradient guidance.
        )
    )
    return config
