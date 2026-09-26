"""Flow Anchoring with noise-conditioned Q-chunking (FAN-NQC).

Critic learning: Noise-conditioned chunk Q and expectile Z, retaining FAN's flow-anchoring
    backup penalty.
Policy learning: One-step flow anchoring; matching policy/critic horizons use FAN's Q-plus-Z
    objective, while shorter policies optimize Z only.
Horizons: horizon_length controls the critic chunk and backup; policy_execution_horizon
    independently controls policy output length.
Action sampling: Draw directly from the one-step policy without critic-based selection or
    flow integration.
Implementation: Inherits FAN optimization and sampling; overrides losses and networks for
    shorter policy horizons.
"""

import copy

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from agents.fan import FANAgent
from utils.flax_utils import ModuleDict, TrainState
from utils.networks import ActorVectorField, Value


class FANNQCAgent(FANAgent):
    """FAN-NQC with independently configurable policy and critic horizons."""

    # Batch preparation.

    def _policy_actions(self, batch):
        return batch['actions'][..., :self.config['policy_execution_horizon'], :].reshape(batch['actions'].shape[0], -1)

    # Critic learning.

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic learning loss and diagnostics."""
        if self.config['policy_execution_horizon'] == self.config['horizon_length']:
            return super().critic_loss(batch, grad_params, rng)
        chunks = batch['actions'].reshape(batch['actions'].shape[0], -1)
        actions = self._policy_actions(batch)
        rng, noise_rng = jax.random.split(rng)
        next_obs = batch['next_observations'][..., -1, :]
        next_actions, noise = self._sample_actions_with_noise(next_obs, noise_rng)
        rng, time_rng = jax.random.split(rng)
        times = jax.random.uniform(time_rng, (actions.shape[0], 1))
        xt = (1 - times) * noise + times * next_actions
        velocity = self.network.select('actor_bc_flow')(next_obs, xt, times)
        br_mse = jnp.square(next_actions - noise - velocity).sum(axis=-1)
        zs = self.network.select('critic_z')(next_obs, next_actions)
        next_z = zs.min(axis=0) if self.config['z_agg'] == 'min' else zs.mean(axis=0)
        target = (batch['rewards'][..., -1] + self.config['discount'] ** self.config['horizon_length']
                  * batch['masks'][..., -1] * (next_z - self.config['alpha2'] * br_mse))
        q = self.network.select('critic')(
            batch['observations'], jnp.concatenate((chunks, noise), axis=-1), params=grad_params)
        valid = batch['valid'][..., -1]
        q_loss = (jnp.square(q - jax.lax.stop_gradient(target)) * valid).mean()
        _, n_rng = jax.random.split(rng)
        n = jax.random.normal(n_rng, actions.shape)
        target_z = self.network.select('target_critic')(
            batch['observations'], jnp.concatenate((chunks, n), axis=-1)).mean(axis=0)
        z = self.network.select('critic_z')(batch['observations'], actions, params=grad_params)
        diff = jax.lax.stop_gradient(target_z) - z
        z_loss = (self.expectile_loss(diff, diff, self.config['expectile']) * valid).mean()
        return q_loss + z_loss, {'critic_loss': q_loss + z_loss, 'q_loss': q_loss, 'z_loss': z_loss,
                                'br_mse': br_mse.mean(), 'q_mean': q.mean(), 'q_max': q.max(),
                                'q_min': q.min(), 'z_mean': z.mean(), 'z_max': z.max(), 'z_min': z.min()}

    # Policy learning.

    def actor_loss(self, batch, grad_params, rng):
        """Compute the policy learning loss and diagnostics."""
        if self.config['policy_execution_horizon'] == self.config['horizon_length']:
            return super().actor_loss(batch, grad_params, rng)
        actions = self._policy_actions(batch)
        x_rng, t_rng, noise_rng, time_rng = jax.random.split(rng, 4)
        x0 = jax.random.normal(x_rng, actions.shape)
        t = jax.random.uniform(t_rng, (actions.shape[0], 1))
        xt = (1 - t) * x0 + t * actions
        pred = self.network.select('actor_bc_flow')(batch['observations'], xt, t, params=grad_params)
        bc_loss = (jnp.square(pred - (actions - x0)).mean(axis=-1) * batch['valid'][..., -1]).mean()
        noise = jax.random.normal(noise_rng, actions.shape)
        times = jax.random.uniform(time_rng, (actions.shape[0], 1))
        actor_actions = self.network.select('actor_onestep_flow')(batch['observations'], noise, params=grad_params)
        xt = (1 - times) * noise + times * actor_actions
        velocity = self.network.select('actor_bc_flow')(batch['observations'], xt, times)
        br_loss = jnp.square(actor_actions - noise - velocity).mean()
        actor_actions = jnp.clip(actor_actions, -1, 1)
        # Z marginalizes the unexecuted chunk suffix, as in NQA. A short policy
        # cannot be passed to full-chunk Q; no fabricated suffix or extra Q loss.
        z = self.network.select('critic_z')(batch['observations'], actor_actions).mean(axis=0)
        z_loss = -z.mean()
        if self.config['normalize_value_loss']:
            z_loss *= jax.lax.stop_gradient(1 / jnp.maximum(jnp.abs(z).mean(), 1e-6))
        loss = bc_loss + self.config['alpha1'] * br_loss + z_loss
        return loss, {'actor_loss': loss, 'bc_flow_loss': bc_loss, 'br_loss': br_loss,
                      'z_loss': z_loss, 'z': z.mean(), 'mse': jnp.square(actor_actions - actions).mean()}

    # Initialization.

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        """Create networks, optimizer state, and the agent configuration."""
        config = dict(config)
        if not config['action_chunking']:
            raise ValueError('FAN-NQC requires action_chunking=True')
        if not isinstance(config['horizon_length'], int) or config['horizon_length'] < 1:
            raise ValueError('horizon_length must be a positive integer')
        if not 0 < config['expectile'] < 1:
            raise ValueError('expectile must be strictly between 0 and 1')
        policy_horizon = config.get('policy_execution_horizon')
        if policy_horizon is None:
            policy_horizon = config['horizon_length']
        if not isinstance(policy_horizon, int) or not 1 <= policy_horizon <= config['horizon_length']:
            raise ValueError('policy_execution_horizon must be between 1 and horizon_length')
        config['policy_execution_horizon'] = policy_horizon
        if policy_horizon == config['horizon_length']:
            return super().create(seed, ex_observations, ex_actions, config)
        rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
        actions = jnp.concatenate([ex_actions] * policy_horizon, axis=-1)
        chunks = jnp.concatenate([ex_actions] * config['horizon_length'], axis=-1)
        q_inputs = jnp.concatenate((chunks, actions), axis=-1)
        critic = Value(hidden_dims=config['value_hidden_dims'], layer_norm=config['layer_norm'],
                       num_ensembles=config['num_qs'])
        actor = ActorVectorField(hidden_dims=config['actor_hidden_dims'], layer_norm=config['actor_layer_norm'],
                                 action_dim=actions.shape[-1])
        modules = {
            'critic_z': (copy.deepcopy(critic), (ex_observations, actions)),
            'critic': (critic, (ex_observations, q_inputs)),
            'target_critic': (copy.deepcopy(critic), (ex_observations, q_inputs)),
            'actor_bc_flow': (actor, (ex_observations, actions, actions[..., :1])),
            'actor_onestep_flow': (copy.deepcopy(actor), (ex_observations, actions)),
        }
        definition = ModuleDict({key: value[0] for key, value in modules.items()})
        params = definition.init(init_rng, **{key: value[1] for key, value in modules.items()})['params']
        params['modules_target_critic'] = params['modules_critic']
        network = TrainState.create(definition, params, tx=optax.adam(config['lr']))
        config.update(ob_dims=ex_observations.shape, action_dim=actions.shape[-1])
        return cls(rng, network, flax.core.FrozenDict(config))


# Configuration.

def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='fan_nqc',  # Agent registry name.
            lr=3e-4,  # Learning rate.

            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation shape; inferred during creation.
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension; inferred during creation.

            batch_size=256,  # Training batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Policy network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Critic network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization in the critic.
            actor_layer_norm=False,  # Whether to use layer normalization in the policy.

            discount=0.995,  # Reward discount factor.
            tau=0.005,  # Target-network update rate.
            num_qs=2,  # Number of Q-critic ensemble members.
            z_agg='mean',

            # Noise-conditioned Q-chunking
            horizon_length=5,  # Critic backup horizon; overridden by main.py.
            action_chunking=True,  # Use action chunks rather than single-action conditioning.
            policy_execution_horizon=ml_collections.config_dict.placeholder(int),  # Number of actions produced for execution per policy call.
            expectile=0.9,  # Expectile for auxiliary value regression.

            # Flow Anchoring
            alpha1=10.0,  # Actor anchoring coefficient.
            alpha2=10.0,  # Critic anchoring coefficient.
            normalize_value_loss=False,
        )
    )
    return config
