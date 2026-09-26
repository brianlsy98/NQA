"""Q-Adjoint Anchoring with expected-return Q-learning (QAA).

Critic learning: Ordinary expected-return Q-learning, without a noise-conditioned critic,
    expectile Z, or DQC.
Policy learning: BC flow matching and straight-path adjoint anchoring using Q gradients;
    flow_steps sets backward-adjoint steps.
Horizons: action_chunking selects full-horizon actions or one action; the TD backup still spans
    horizon_length transitions.
Action sampling: Draw directly from the one-step policy without critic-based selection.
Implementation: Inherits NQA's adjoint recursion and optimization; defines its own critic,
    actor, sampler, and networks.
"""

import copy

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from agents.nqa import NQAAgent
from utils.flax_utils import ModuleDict, TrainState
from utils.networks import ActorVectorField, Value


class QAAAgent(NQAAgent):
    """NQA's anchoring actor, driven by the gradient of expected Q."""

    # Batch preparation.

    def _actions(self, batch):
        if self.config['action_chunking']:
            return batch['actions'].reshape(batch['actions'].shape[0], -1)
        return batch['actions'][..., 0, :]

    # Critic learning.

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic learning loss and diagnostics."""
        actions = self._actions(batch)
        next_obs = batch['next_observations'][..., -1, :]
        next_actions = self.sample_actions(next_obs, rng)
        next_q = self.network.select('target_critic')(next_obs, next_actions).mean(axis=0)
        # Dataset rewards are already cumulative discounted H-step rewards.
        target = jax.lax.stop_gradient(
            batch['rewards'][..., -1] + self.config['discount'] ** self.config['horizon_length']
            * batch['masks'][..., -1] * next_q)
        q = self.network.select('critic')(batch['observations'], actions, params=grad_params)
        loss = (jnp.square(q - target) * batch['valid'][..., -1]).mean()
        return loss, {'critic_loss': loss, 'q_mean': q.mean(), 'q_max': q.max(), 'q_min': q.min()}

    # Policy learning.

    def actor_loss(self, batch, grad_params, rng):
        """Compute the policy learning loss and diagnostics."""
        actions = self._actions(batch)
        x_rng, t_rng, noise_rng = jax.random.split(rng, 3)
        x0 = jax.random.normal(x_rng, actions.shape)
        t = jax.random.uniform(t_rng, (actions.shape[0], 1))
        xt = (1 - t) * x0 + t * actions
        pred = self.network.select('actor_bc_flow')(batch['observations'], xt, t, params=grad_params)
        bc_loss = (jnp.square(pred - (actions - x0)).mean(axis=-1)
                   * batch['valid'][..., -1]).mean()

        noise = jax.random.normal(noise_rng, actions.shape)
        action = self.network.select('actor_one_step')(batch['observations'], noise, params=grad_params)
        action = jnp.clip(action, -1, 1)
        h = 1.0 / self.config['flow_steps']
        ts = jnp.arange(self.config['flow_steps'])[:, None, None] * h * jnp.ones_like(noise[None, ..., :1])
        xs = noise[None] + ts * (jax.lax.stop_gradient(action) - noise)[None]
        # Expected Q, not the expectile Z used by NQA.
        value = lambda a: self.network.select('critic')(batch['observations'], a).mean(axis=0).sum()
        adj = -jax.grad(value)(jax.lax.stop_gradient(action)) * self.config['inv_temp']
        adjs = self.adjoint_backwards(batch['observations'], xs, ts, adj)
        sigmas2 = 2 * (1 - ts + h) / (ts + h)
        obs = jnp.broadcast_to(batch['observations'], (self.config['flow_steps'], *batch['observations'].shape))
        target = self.network.select('actor_bc_flow')(obs, xs, ts)
        correction = sigmas2 * adjs / 2
        if self.config['tr_bound'] != -1:
            correction = jnp.clip(correction, -self.config['tr_bound'], self.config['tr_bound'])
        target = jax.lax.stop_gradient(target - correction)
        adj_loss = jnp.square((action - noise)[None] - target).sum(axis=-1).sum(axis=0).mean()
        loss = bc_loss + adj_loss
        return loss, {'bc_flow_loss': bc_loss, 'adj_loss': adj_loss,
                      'adj_max': jnp.abs(adj).max(), 'adj_std': jnp.abs(adj).std(),
                      'adj_mean': jnp.abs(adj).mean()}

    # Action sampling.

    @jax.jit
    def sample_actions(self, observations, rng):
        """Draw actions directly from the one-step policy."""
        return self._sample_actions_with_noise(observations, rng)[0]

    # Initialization.

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        """Create networks, optimizer state, and the agent configuration."""
        config = dict(config)
        if not isinstance(config['horizon_length'], int) or config['horizon_length'] < 1:
            raise ValueError('horizon_length must be a positive integer')
        if config['flow_steps'] < 1:
            raise ValueError('flow_steps must be positive')
        if config['tr_bound'] < 0 and config['tr_bound'] != -1:
            raise ValueError('tr_bound must be nonnegative or -1')
        rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
        actions = (jnp.concatenate([ex_actions] * config['horizon_length'], axis=-1)
                   if config['action_chunking'] else ex_actions)
        critic = Value(hidden_dims=config['value_hidden_dims'],
                       layer_norm=config['value_layer_norm'], num_ensembles=config['num_qs'])
        actor = ActorVectorField(hidden_dims=config['actor_hidden_dims'],
                                 layer_norm=config['actor_layer_norm'], action_dim=actions.shape[-1])
        modules = {
            'critic': (critic, (ex_observations, actions)),
            'target_critic': (copy.deepcopy(critic), (ex_observations, actions)),
            'actor_bc_flow': (actor, (ex_observations, actions, actions[..., :1])),
            'actor_one_step': (copy.deepcopy(actor), (ex_observations, actions)),
        }
        definition = ModuleDict({key: value[0] for key, value in modules.items()})
        params = definition.init(init_rng, **{key: value[1] for key, value in modules.items()})['params']
        params['modules_target_critic'] = params['modules_critic']
        network = TrainState.create(definition, params, tx=optax.adam(config['lr']))
        # NQA's inherited one-step sampler uses the full policy width.
        config.update(ob_dims=ex_observations.shape, action_dim=actions.shape[-1])
        return cls(rng, network, flax.core.FrozenDict(config))


# Configuration.

def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='qaa',  # Agent registry name.
            lr=3e-4,  # Learning rate.

            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation shape; inferred during creation.
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension; inferred during creation.

            batch_size=256,  # Training batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Policy network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Critic network hidden dimensions.
            value_layer_norm=True,  # Whether to use layer normalization in the critic.
            actor_layer_norm=False,  # Whether to use layer normalization in the policy.

            discount=0.99,  # Reward discount factor.
            tau=0.005,  # Target-network update rate.
            num_qs=2,  # Number of Q-critic ensemble members.

            # Expected-return critic and policy horizons
            horizon_length=5,  # Critic backup horizon; overridden by main.py.
            action_chunking=True,  # Use action chunks rather than single-action conditioning.

            # Q-Adjoint Anchoring
            flow_steps=10,  # Flow-integration or backward-adjoint steps; see the policy overview.
            tr_bound=2.0,  # Bound on the adjoint correction; -1 disables clipping.
            inv_temp=0.3,  # Inverse temperature scaling critic-gradient guidance.
        )
    )
    return config
