"""QAM flow teaching with FQL one-step policy learning (QAMF).

Critic learning: use_nqc selects expected-return Q or noise-conditioned Q with expectile Z.
Policy learning: Train a QAM teacher and distill it into a one-step actor while maximizing Q;
    shorter NQC policies maximize Z instead.
Horizons: action_chunking sets critic conditioning; NQC additionally permits a shorter
    policy_execution_horizon. horizon_length always sets the TD backup.
Action sampling: Draw directly from the one-step policy in both expected-return and NQC modes.
Implementation: Inherits QAM optimization and flow integration, with explicit critic, actor,
    sampling, and network overrides.
"""

import copy

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from agents.ablation.qam_nqc import QAMNQCAgent
from agents.observation2.nfql import NFQLAgent
from agents.qam import QAMAgent
from utils.flax_utils import ModuleDict, TrainState
from utils.networks import ActorVectorField, Value


class QAMFAgent(QAMAgent):
    """Distill the QAM teacher while maximizing Q with FQL's actor objective."""

    _actions = staticmethod(NFQLAgent._actions)

    # Critic learning.

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic learning loss and diagnostics."""
        if self.config['use_nqc']:
            chunks = self._actions(batch['actions'], self.config)
            actions = self._policy_actions(batch['actions'])
            rng, noise_rng = jax.random.split(rng)
            next_obs = batch['next_observations'][..., -1, :]
            next_actions, noise = self._sample_actions_with_noise(next_obs, noise_rng)
            next_z = self.network.select('critic_z')(next_obs, next_actions).mean(axis=0)
            target = (batch['rewards'][..., -1] + self.config['discount'] ** self.config['horizon_length']
                      * batch['masks'][..., -1] * next_z)
            q = self.network.select('critic')(
                batch['observations'], jnp.concatenate((chunks, noise), axis=-1), params=grad_params)
            valid = batch['valid'][..., -1]
            q_loss = (jnp.square(q - jax.lax.stop_gradient(target)) * valid).mean()
            _, z_rng = jax.random.split(rng)
            z_noise = jax.random.normal(z_rng, actions.shape)
            target_z = self.network.select('target_critic')(
                batch['observations'], jnp.concatenate((chunks, z_noise), axis=-1)).mean(axis=0)
            z = self.network.select('critic_z')(batch['observations'], actions, params=grad_params)
            diff = jax.lax.stop_gradient(target_z) - z
            weight = jnp.where(diff >= 0, self.config['expectile'], 1 - self.config['expectile'])
            z_loss = (weight * diff**2 * valid).mean()
            return q_loss + z_loss, {'critic_loss': q_loss + z_loss, 'q_loss': q_loss,
                                    'z_loss': z_loss, 'q_mean': q.mean(), 'q_max': q.max(),
                                    'q_min': q.min(), 'z_mean': z.mean(), 'z_max': z.max(), 'z_min': z.min()}
        return QAMAgent.critic_loss(self, batch, grad_params, rng)

    # Batch preparation.

    def _policy_actions(self, actions):
        return actions[..., :self.config['policy_execution_horizon'], :].reshape(actions.shape[0], -1)

    # Policy learning.

    def adj_matching(self, obs, rng, flow_steps=None):
        if not self.config['use_nqc']:
            return QAMAgent.adj_matching(self, obs, rng, flow_steps)
        # NQC's helper stores full policy width; QAM stores primitive width.
        width = self.config['action_dim'] * self.config['policy_execution_horizon']
        agent = self.replace(config=self.config.copy({'action_dim': width}))
        return QAMNQCAgent.adj_matching(agent, obs, rng, flow_steps)

    def actor_loss(self, batch, grad_params, rng):
        """Compute the policy learning loss and diagnostics."""
        teacher_rng, noise_rng, q_rng = jax.random.split(rng, 3)
        # The teacher trains on policy prefixes, while NQC still observes full chunks.
        teacher_batch = dict(batch, actions=batch['actions'][..., :self.config['policy_execution_horizon'], :])
        teacher_loss, info = QAMAgent.actor_loss(self, teacher_batch, grad_params, teacher_rng)
        actions = self._policy_actions(batch['actions'])
        noise = jax.random.normal(noise_rng, actions.shape)
        model = ('slow' if self.config['inv_temp'] == 0 else
                 'slow,fast' if self.config['residual'] else 'fast')
        target = jax.lax.stop_gradient(
            self.compute_flow_actions(batch['observations'], noise, model=model))
        pred = self.network.select('actor_onestep_flow')(
            batch['observations'], noise, params=grad_params)
        distill_loss = jnp.square(pred - target).mean()
        pred = jnp.clip(pred, -1, 1)
        short_policy = (self.config['use_nqc'] and self.config['action_chunking']
                        and self.config['policy_execution_horizon'] < self.config['horizon_length'])
        if short_policy:
            # Q needs the entire chunk; Z marginalizes its remaining actions,
            # as in NQA. Do not fabricate future actions for the one-action actor.
            q = self.network.select('critic_z')(batch['observations'], pred).mean(axis=0)
        elif self.config['use_nqc']:
            # Monte Carlo expected noisy Q, independent of the actor noise.
            pred = jnp.concatenate((pred, jax.random.normal(q_rng, pred.shape)), axis=-1)
            q = self.network.select('critic')(batch['observations'], pred).mean(axis=0)
        else:
            q = self.network.select('critic')(batch['observations'], pred).mean(axis=0)
        q_loss = -q.mean()
        loss = teacher_loss + self.config['fql_alpha'] * distill_loss + q_loss
        return loss, {**info, 'fql_distill_loss': distill_loss,
                      'fql_q_loss': q_loss, 'actor_loss': loss}

    # Action sampling.

    def _sample_actions_with_noise(self, observations, rng):
        """Draw one policy sample and retain its noise for critic conditioning."""
        width = self.config['action_dim'] * self.config['policy_execution_horizon']
        noises = jax.random.normal(rng, observations.shape[:-len(self.config['ob_dims'])] + (width,))
        actions = self.network.select('actor_onestep_flow')(observations, noises)
        return jnp.clip(actions, -1, 1), noises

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
        if config['fql_alpha'] < 0:
            raise ValueError('fql_alpha must be nonnegative')
        if config['q_agg'] != 'mean':
            raise ValueError('QAMF uses mean critic aggregation')
        if config['use_nqc'] and not 0 < config['expectile'] < 1:
            raise ValueError('expectile must be strictly between 0 and 1')
        critic_horizon = config['horizon_length'] if config['action_chunking'] else 1
        policy_horizon = config.get('policy_execution_horizon')
        if policy_horizon is None:
            policy_horizon = critic_horizon
        if not isinstance(policy_horizon, int) or not 1 <= policy_horizon <= critic_horizon:
            raise ValueError('policy_execution_horizon must be between 1 and the critic action horizon')
        if not config['use_nqc'] and policy_horizon != critic_horizon:
            raise ValueError('Expected-return QAMF requires matching critic/policy action horizons; use action_chunking=False for single actions')
        config['policy_execution_horizon'] = policy_horizon
        rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
        actions = jnp.concatenate([ex_actions] * policy_horizon, axis=-1)
        chunks = jnp.concatenate([ex_actions] * critic_horizon, axis=-1)
        q_actions = (jnp.concatenate((chunks, actions), axis=-1)
                     if config['use_nqc'] else actions)
        critic = Value(hidden_dims=config['value_hidden_dims'],
                       layer_norm=config['value_layer_norm'], num_ensembles=config['num_qs'])
        actor = ActorVectorField(hidden_dims=config['actor_hidden_dims'],
                                 layer_norm=config['actor_layer_norm'], action_dim=actions.shape[-1])
        times = actions[..., :1]
        modules = {
            'critic': (critic, (ex_observations, q_actions)),
            'target_critic': (copy.deepcopy(critic), (ex_observations, q_actions)),
            'actor_slow': (actor, (ex_observations, actions, times)),
            'target_actor_slow': (copy.deepcopy(actor), (ex_observations, actions, times)),
            'actor_fast': (copy.deepcopy(actor), (ex_observations, actions, times)),
            'actor_onestep_flow': (copy.deepcopy(actor), (ex_observations, actions)),
        }
        if config['use_nqc']:
            z = Value(hidden_dims=config['value_hidden_dims'],
                      layer_norm=config['value_layer_norm'], num_ensembles=config['num_zs'])
            modules['critic_z'] = (z, (ex_observations, actions))
        definition = ModuleDict({key: value[0] for key, value in modules.items()})
        params = definition.init(init_rng, **{key: value[1] for key, value in modules.items()})['params']
        params['modules_target_critic'] = params['modules_critic']
        params['modules_target_actor_slow'] = params['modules_actor_slow']
        tx = optax.adam(config['lr'])
        if config['clip_grad']:
            tx = optax.chain(optax.clip_by_global_norm(1.0), tx)
        network = TrainState.create(definition, params, tx=tx)
        config.update(ob_dims=ex_observations.shape, action_dim=ex_actions.shape[-1])
        return cls(rng, network, flax.core.FrozenDict(config))


# Configuration.

def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='qamf',  # Agent registry name.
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
            q_agg='mean',

            # Critic and policy horizons
            horizon_length=5,  # Critic backup horizon; overridden by main.py.
            action_chunking=True,  # Use action chunks rather than single-action conditioning.
            policy_execution_horizon=ml_collections.config_dict.placeholder(int),  # Number of actions produced for execution per policy call.

            # Noise-conditioned critic
            use_nqc=False,
            num_zs=2,  # Number of Z-critic ensemble members.
            expectile=0.9,  # Expectile for auxiliary value regression.

            # QAM teacher and FQL distillation
            flow_steps=10,  # Flow-integration or backward-adjoint steps; see the policy overview.
            inv_temp=0.3,  # Inverse temperature scaling critic-gradient guidance.
            fql_alpha=10.0,  # Weight of one-step policy distillation.
            target_actor=True,
            residual=False,
            clip_adj=True,
            clip_grad=True,
            use_target_grad=True,
        )
    )
    return config
