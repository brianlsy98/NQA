"""Implicit Flow Q-Learning (IFQL).

Critic learning: Expected-return Q-learning bootstrapped from an expectile value function.
Policy learning: Behavioral flow matching; policy improvement is performed by candidate
    selection.
Horizons: action_chunking selects full-horizon actions or one action; the TD backup still spans
    horizon_length transitions.
Action sampling: Integrate flow_steps steps for best_of_n candidates and select the highest
    mean Q.
Implementation: Standalone agent with local loss, update, sampling, and initialization methods.
"""

import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, Value


class IFQLAgent(flax.struct.PyTreeNode):
    """Implicit Flow Q-Learning (IFQL) agent with Q-chunking."""

    # Agent state.
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    # Loss helpers.

    @staticmethod
    def expectile_loss(adv, diff, expectile):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**2)

    # Critic learning.

    def value_loss(self, batch, grad_params):
        """Compute the auxiliary value learning loss and diagnostics."""
        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        else:
            batch_actions = batch["actions"][..., 0, :]

        qs = self.network.select('target_critic')(batch['observations'], actions=batch_actions)
        q = qs.mean(axis=0)
        v = self.network.select('value')(batch['observations'], params=grad_params)
        value_loss = self.expectile_loss(q - v, q - v, self.config['kappa']).mean()

        return value_loss, {
            'value_loss': value_loss,
            'v_mean': v.mean(),
            'v_max': v.max(),
            'v_min': v.min(),
        }

    def critic_loss(self, batch, grad_params):
        """Compute the critic learning loss and diagnostics."""
        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        else:
            batch_actions = batch["actions"][..., 0, :]

        next_v = self.network.select('value')(batch['next_observations'][..., -1, :])
        q = batch['rewards'][..., -1] + \
            (self.config['discount'] ** self.config["horizon_length"]) * batch['masks'][..., -1] * next_v

        qs = self.network.select('critic')(batch['observations'], actions=batch_actions, params=grad_params)
        critic_loss = (((qs - q) ** 2) * batch['valid'][..., -1]).mean()
        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    # Policy learning.

    def actor_loss(self, batch, grad_params, rng=None):
        """Compute the policy learning loss and diagnostics."""
        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        else:
            batch_actions = batch["actions"][..., 0, :]
        batch_size, action_dim = batch_actions.shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)

        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch_actions
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_flow')(batch['observations'], x_t, t, params=grad_params)
        actor_loss = jnp.mean(jnp.square(pred - vel).mean(axis=-1) * batch["valid"][..., -1])

        return actor_loss, {
            'actor_loss': actor_loss,
        }

    # Optimization.

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Combine the enabled critic and policy losses with logging metrics."""
        info = {}
        rng = rng if rng is not None else self.rng

        value_loss, value_info = self.value_loss(batch, grad_params)
        for k, v in value_info.items():
            info[f'value/{k}'] = v

        critic_loss, critic_info = self.critic_loss(batch, grad_params)
        for k, v in critic_info.items():
            info[f'critic/{k}'] = v

        rng, actor_rng = jax.random.split(rng)
        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = value_loss + critic_loss + actor_loss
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

    @jax.jit
    def sample_actions(
        self,
        observations,
        rng,
    ):
        """Return actions using the configured policy and candidate-selection rule."""
        action_dim = self.config['action_dim'] * (
            self.config['horizon_length'] if self.config['action_chunking'] else 1
        )
        actions = jax.random.normal(
            rng,
            (
                *observations.shape[:-len(self.config['ob_dims'])],
                self.config['best_of_n'],
                action_dim,
            ),
        )
        n_observations = jnp.repeat(
            observations[..., None, :], self.config['best_of_n'], axis=-2
        )
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], self.config['best_of_n'], 1), i / self.config['flow_steps'])
            vels = self.network.select('actor_flow')(n_observations, actions, t, is_encoded=True)
            actions = actions + vels / self.config['flow_steps']
        actions = jnp.clip(actions, -1, 1)

        # Pick the action with the highest Q-value.
        q = self.network.select('critic')(n_observations, actions=actions).mean(axis=0)
        indices = jnp.argmax(q, axis=-1)
        batch_shape = indices.shape
        indices = indices.reshape(-1)
        batch_size = len(indices)
        actions = jnp.reshape(
            actions, (-1, self.config['best_of_n'], action_dim)
        )[jnp.arange(batch_size), indices, :].reshape(batch_shape + (action_dim,))
        return actions

    # Initialization.

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example batch of observations.
            ex_actions: Example batch of actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape
        action_dim = ex_actions.shape[-1]

        if config["action_chunking"]:
            full_actions = jnp.concatenate([ex_actions] * config["horizon_length"], axis=-1)
        else:
            full_actions = ex_actions
        full_action_dim = full_actions.shape[-1]

        value_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=1,
        )
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=config["num_qs"],
        )
        actor_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=full_action_dim,
            layer_norm=config['actor_layer_norm'],
        )

        network_info = dict(
            value=(value_def, (ex_observations,)),
            critic=(critic_def, (ex_observations, full_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, full_actions)),
            actor_flow=(actor_flow_def, (ex_observations, full_actions, ex_times)),
        )
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)
        network_tx = optax.adam(learning_rate=config['lr'])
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
            agent_name='ifql',  # Agent registry name.
            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation shape; inferred during creation.
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension; inferred during creation.

            # Common hyperparamters
            lr=3e-4,  # Learning rate.
            batch_size=256,  # Training batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Policy network hidden dimensions.
            actor_layer_norm=False,  # Whether to use layer normalization in the policy.
            value_hidden_dims=(512, 512, 512, 512),  # Critic network hidden dimensions.
            value_layer_norm=True,  # Whether to use layer normalization in the critic.

            # Q-chunking hyperparameters
            horizon_length=5,  # Critic backup horizon; overridden by main.py.
            action_chunking=True,  # Use action chunks rather than single-action conditioning.

            # RL hyperparameters
            num_qs=2,  # Number of Q-critic ensemble members.

            discount=0.99,  # Reward discount factor.
            tau=0.005,  # Target-network update rate.
            flow_steps=10,  # Flow-integration or backward-adjoint steps; see the policy overview.

            # Main hyperparameter(s)
            kappa=0.9,  # (key parameter to tune) IQL expectile.

            # Other hyperparameter(s)
            best_of_n=32,  # Number of action samples for rejection sampling.
        )
    )
    return config
