"""Flow-Anchored Noise-conditioned Q-learning (FAN).

Critic learning: Noise-conditioned Q and expectile Z learning, with a flow-anchoring penalty in
    the TD target.
Policy learning: BC flow matching and one-step flow anchoring, with Q and Z maximization; no
    flow integration is used.
Horizons: action_chunking selects full-horizon actions or one action; the TD backup still spans
    horizon_length transitions.
Action sampling: Draw actions directly from the one-step policy without critic-based selection.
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


class FANAgent(flax.struct.PyTreeNode):
    """Flow-Anchored Noise-conditioned Q-Chunking (FANQC) agent."""

    # Agent state.
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    # Batch preparation.

    def _actions(self, batch):
        if self.config.get('action_chunking', True):
            return batch['actions'].reshape(batch['actions'].shape[0], -1)
        return batch['actions'][..., 0, :]

    # Loss helpers.

    @staticmethod
    def expectile_loss(adv, diff, expectile, power=2):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**power)

    # Critic learning.

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic learning loss and diagnostics."""
        batch_action_chunks = self._actions(batch)
        batch_size, action_dim = batch_action_chunks.shape

        # Q loss.
        # Actor Next Actions.
        rng, noise_rng = jax.random.split(rng)
        next_observations = batch['next_observations'][..., -1, :]
        actor_next_actions, noises = self._sample_actions_with_noise(next_observations, noise_rng)

        # Flow Anchoring (Next State, Next Actions).
        rng, time_rng = jax.random.split(rng)
        times = jax.random.uniform(time_rng, (batch_size, 1))
        actor_next_actions_times = (1 - times) * noises + times * actor_next_actions
        target_flow_actions = self.network.select('actor_bc_flow')(next_observations, actor_next_actions_times, times)  # (B, A)
        br_mse = jnp.square(actor_next_actions - noises - (target_flow_actions)).sum(axis=-1)  # (B,)

        # Next Z.
        next_zs = self.network.select('critic_z')(next_observations, actions=actor_next_actions)
        if self.config['z_agg'] == 'min':
            next_z = next_zs.min(axis=0)
        else:
            next_z = next_zs.mean(axis=0)

        # Target Q.
        target_q = (
            batch['rewards'][..., -1]
            + (self.config['discount'] ** self.config['horizon_length'])
            * batch['masks'][..., -1]
            * (next_z - self.config['alpha2'] * br_mse)
        )
        q = self.network.select('critic')(
            batch['observations'], actions=jnp.concatenate((batch_action_chunks, noises), axis=-1), params=grad_params
        )
        q_loss = (jnp.square(q - target_q) * batch['valid'][..., -1]).mean()

        # Z loss.
        z = self.network.select('critic_z')(batch['observations'], actions=batch_action_chunks, params=grad_params)  # (2, B)
        rng, n_rng = jax.random.split(rng)
        n = jax.random.normal(n_rng, (batch_size, action_dim))
        target_zs = self.network.select('target_critic')(
            batch['observations'], actions=jnp.concatenate((batch_action_chunks, n), axis=-1)
        )  # (2, B)
        target_z = target_zs.mean(axis=0)
        z_loss = (
            self.expectile_loss(target_z - z, target_z - z, expectile=self.config['expectile'])
            * batch['valid'][..., -1]
        ).mean()

        critic_loss = q_loss + z_loss

        return critic_loss, {
            'critic_loss': critic_loss,
            'br_mse': br_mse.mean(),
            'q_loss': q_loss,
            'z_loss': z_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
            'z_mean': z.mean(),
            'z_max': z.max(),
            'z_min': z.min(),
        }

    # Policy learning.

    def actor_loss(self, batch, grad_params, rng):
        """Compute the policy learning loss and diagnostics."""
        batch_actions = self._actions(batch)
        batch_size, action_dim = batch_actions.shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)

        # BC flow loss.
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch_actions
        vel = x_1 - x_0
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1

        pred = self.network.select('actor_bc_flow')(batch['observations'], x_t, t, params=grad_params)
        bc_flow_loss = jnp.mean(jnp.square(pred - vel).mean(axis=-1) * batch['valid'][..., -1])

        # Distillation (Flow Anchoring) loss.
        rng, noise_rng, time_rng = jax.random.split(rng, 3)
        noises = jax.random.normal(noise_rng, (batch_size, action_dim))
        times = jax.random.uniform(time_rng, (batch_size, 1))
        actor_actions = self.network.select('actor_onestep_flow')(batch['observations'], noises, params=grad_params)
        actor_actions_times = (1 - times) * noises + times * actor_actions
        target_flow_actions = self.network.select('actor_bc_flow')(batch['observations'], actor_actions_times, times)
        br_loss = jnp.mean((actor_actions - noises - (target_flow_actions)) ** 2)

        actor_actions = jnp.clip(actor_actions, -1, 1)

        # Q loss.
        rng, n_rng = jax.random.split(rng)
        n = jax.random.normal(n_rng, (batch_size, action_dim))
        qs = self.network.select('critic')(
            batch['observations'], actions=jnp.concatenate((actor_actions, n), axis=-1)
        )
        q = jnp.mean(qs, axis=0)
        q_loss = -q.mean()
        if self.config['normalize_value_loss']:
            lam = jax.lax.stop_gradient(1 / jnp.abs(q).mean())
            q_loss = lam * q_loss

        # Z loss.
        zs = self.network.select('critic_z')(batch['observations'], actions=actor_actions)
        z = jnp.mean(zs, axis=0)
        z_loss = -z.mean()
        if self.config['normalize_value_loss']:
            lam = jax.lax.stop_gradient(1 / jnp.abs(z).mean())
            z_loss = lam * z_loss

        # Total loss.
        actor_loss = bc_flow_loss + self.config['alpha1'] * br_loss + q_loss + z_loss

        # Additional metrics for logging.
        actions = self.sample_actions(batch['observations'], rng=rng)
        mse = jnp.mean((actions - batch_actions) ** 2)

        return actor_loss, {
            'actor_loss': actor_loss,
            'bc_flow_loss': bc_flow_loss,
            'br_loss': br_loss,
            'q_loss': q_loss,
            'z_loss': z_loss,
            'q': q.mean(),
            'z': z.mean(),
            'mse': mse,
        }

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
        actions = self.network.select('actor_onestep_flow')(observations, noises)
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
        """Create a new agent.

        Args:
            seed: Random seed.
            ex_observations: Example observations.
            ex_actions: Example actions.
            config: Configuration dictionary.
        """
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        full_actions = (jnp.concatenate([ex_actions] * config['horizon_length'], axis=-1)
                        if config.get('action_chunking', True) else ex_actions)
        ex_times = full_actions[..., :1]
        ob_dims = ex_observations.shape
        action_dim = full_actions.shape[-1]

        # Define networks.
        critic_z_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
        )
        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
        )
        actor_bc_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
        )
        actor_onestep_flow_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=action_dim,
            layer_norm=config['actor_layer_norm'],
        )

        network_info = dict(
            critic_z=(critic_z_def, (ex_observations, full_actions)),
            critic=(critic_def, (ex_observations, jnp.concatenate((full_actions, full_actions), axis=-1))),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, jnp.concatenate((full_actions, full_actions), axis=-1))),
            actor_bc_flow=(actor_bc_flow_def, (ex_observations, full_actions, ex_times)),
            actor_onestep_flow=(actor_onestep_flow_def, (ex_observations, full_actions)),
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
            agent_name='fan',  # Agent registry name.
            action_chunking=True,  # Use action chunks rather than single-action conditioning.
            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation shape; inferred during creation.
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension; inferred during creation.
            lr=3e-4,  # Learning rate.
            batch_size=256,  # Training batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Policy network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Critic network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization in the critic.
            actor_layer_norm=False,  # Whether to use layer normalization in the policy.
            discount=0.995,  # Reward discount factor.
            tau=0.005,  # Target-network update rate.
            horizon_length=5,  # Critic backup horizon; overridden by main.py.
            num_qs=2,  # Number of Q-critic ensemble members.
            z_agg='mean',  # Aggregation method for target Z values.
            alpha1=10.0,  # Actor BC Flow Anchoring coefficient (need to be tuned for each environment).
            alpha2=10.0,  # Critic BC Flow Anchoring coefficient (need to be tuned for each environment).
            expectile=0.9,  # Expectile for auxiliary value regression.
            normalize_value_loss=False,  # Whether to normalize the value loss.
        )
    )
    return config
