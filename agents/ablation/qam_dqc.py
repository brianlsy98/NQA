"""QAM policy learning with Decoupled Q-Chunking (QAM-DQC).

Critic learning: Chunk Q, a distilled action critic, and an implicit value function.
Policy learning: BC flow matching and QAM adjoint matching using action-critic gradients.
Horizons: horizon_length controls the critic backup; policy_execution_horizon independently
    controls policy output length.
Action sampling: Integrate the guided flow and rank best_of_n candidates with the action critic.
Implementation: Standalone composition of DQC critic learning and QAM policy learning.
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


def apply_bfn(sample_fn, score_fn, n):
    def fn(rng):
        y = jax.vmap(sample_fn)(jax.random.split(rng, n))
        scores = jax.vmap(score_fn)(y)
        indices = jnp.argmax(scores, axis=0)
        y_reshaped = y.reshape((n, -1, y.shape[-1]))
        batch_size = y_reshaped.shape[1]
        indices_reshaped = indices.reshape(-1)
        y_out = y_reshaped[indices_reshaped, jnp.arange(batch_size)].reshape((y.shape[1:]))
        return y_out
    return fn


class QAMDQCAgent(flax.struct.PyTreeNode):
    """QAM's adjoint-matching flow actor combined with DQC's decoupled Q-chunking critic.

    Ablation for the NQA paper: tests whether Q-Adjoint Matching's policy training and
    Decoupled Q-Chunking's critic training compose when swapped into each other's agent.
    """

    # Agent state.
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    # Critic learning.

    def chunk_critic_loss(self, batch, grad_params, rng):
        """Compute the chunk-critic learning loss and diagnostics."""
        batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))

        next_v = self.network.select('value')(batch['next_observations'][..., -1, :])
        target_v = batch['rewards'][..., -1] + \
            (self.config['discount'] ** self.config['horizon_length']) * batch['masks'][..., -1] * next_v
        q = self.network.select('chunk_critic')(batch['observations'], actions=batch_actions, params=grad_params)
        critic_loss = (jnp.square(q - target_v) * batch['valid'][..., -1]).mean()

        return critic_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    def action_critic_loss(self, batch, grad_params, rng):
        """Compute the action-critic and implicit-value losses and diagnostics."""
        chunk_next_observations = batch["next_observations"][..., -1, :]
        batch_chunk_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        if self.config["use_chunk_critic"]:
            target_v = self.network.select('chunk_critic')(batch['observations'], actions=batch_chunk_actions)
        else:
            next_v = self.network.select('value')(chunk_next_observations)
            target_v = batch["rewards"][..., -1:] + \
                (self.config['discount'] ** self.config['horizon_length']) * batch['masks'][..., -1] * next_v

        q = self.network.select('action_critic')(batch['observations'],
            actions=batch['actions'].reshape(batch['actions'].shape[0], -1)[..., :self.config["ac_action_dim"]], params=grad_params)

        weight = jnp.where(target_v >= q, self.config['kappa_d'], (1 - self.config['kappa_d']))
        if self.config["distill_method"] == "expectile":
            critic_loss = (weight * jnp.square(q - target_v) * batch['valid'][..., -1]).mean()
        elif self.config["distill_method"] == "quantile":
            critic_loss = (weight * jnp.abs(q - target_v) * batch['valid'][..., -1]).mean()
        else:
            raise NotImplementedError

        total_loss = critic_loss
        info = {'critic_loss': critic_loss, 'q_mean': q.mean(), 'q_max': q.max(), 'q_min': q.min()}

        ex_actions = batch['actions'].reshape(batch['actions'].shape[0], -1)[..., :self.config["ac_action_dim"]]
        ex_qs = self.network.select('target_action_critic')(batch['observations'], actions=ex_actions)

        if self.config['q_agg'] == "mean":
            ex_q = ex_qs.mean(axis=0)
        else:
            ex_q = ex_qs.min(axis=0)

        v = self.network.select('value')(batch["observations"], params=grad_params)

        if self.config["implicit_backup_type"] == "expectile":
            weight = jnp.where(ex_q >= v, self.config['kappa_b'], (1 - self.config['kappa_b']))
            value_loss = (weight * jnp.square(v - ex_q) * batch['valid'][..., -1]).mean()
        elif self.config["implicit_backup_type"] == "quantile":
            weight = jnp.where(ex_q >= v, self.config['kappa_b'], (1 - self.config['kappa_b']))
            value_loss = (weight * jnp.abs(v - ex_q) * batch['valid'][..., -1]).mean()
        else:
            raise NotImplementedError

        total_loss += value_loss
        info.update({"value_loss": value_loss, "adv": (ex_q - v).mean(), "v_mean": v.mean(), "v_max": v.max(), "v_min": v.min()})

        return total_loss, info

    # Policy learning.

    @partial(jax.jit, static_argnames=("flow_steps"))
    def adj_matching(self, obs, rng, flow_steps=None):
        flow_steps = self.config["flow_steps"] if flow_steps is None else flow_steps

        action_dim = self.config["ac_action_dim"]
        x = jax.random.normal(rng, shape=obs.shape[:-1] + (action_dim,))

        actor_slow = self.network.select("target_actor_slow" if self.config["target_actor"] else "actor_slow")

        h = 1 / flow_steps
        xs = [x]
        ts = []
        for i, key in zip(range(flow_steps), jax.random.split(rng, flow_steps)):
            t = i / flow_steps * jnp.ones_like(x[..., 0:1])
            sigma = jnp.sqrt(2 * (1 - t + h) / (t + h))
            noise = jax.random.normal(key, x.shape)
            if i != flow_steps - 1:
                if self.config["residual"]:
                    v = self.network.select("actor_fast")(obs, x, t) + actor_slow(obs, x, t)
                else:
                    v = self.network.select("actor_fast")(obs, x, t)
                x = x + h * (2 * v - x / (t + h)) + jnp.sqrt(h) * sigma * noise
            else:  # use ODE integration for the last step following the adjoint-matching paper
                x = x + h * actor_slow(obs, x, t)

            xs.append(x)
            ts.append(t)

        # Compute the (action) critic's action gradient as the adjoint state initialization.
        critic_network = "target_action_critic" if self.config["use_target_grad"] else "action_critic"
        if self.config['clip_adj']:
            grad_fn = jax.grad(lambda x, y: self.network.select(critic_network)(x, jnp.clip(y, -1., 1.)).mean(axis=0).sum(), 1)
        else:
            grad_fn = jax.grad(lambda x, y: self.network.select(critic_network)(x, y).mean(axis=0).sum(), 1)

        adj = -grad_fn(obs, xs[-1]) * self.config["inv_temp"]
        pre_adj_info = {
            "adj_max": jnp.abs(adj).max(),
            "adj_std": jnp.abs(adj).std(),
            "adj_mean": jnp.abs(adj).mean(),
        }
        adjs = []
        for i in reversed(range(flow_steps)):
            t = (i / flow_steps) * jnp.ones_like(x[..., 0:1])

            def fn(xi):
                return 2 * actor_slow(obs, xi, t + h) - xi / (t + h)

            vjp = jax.vjp(fn, xs[i])[1](adj)[0]
            adj = adj + h * vjp

            adjs.append(adj)
        return jnp.stack(xs[:-1], axis=0), jnp.stack(list(reversed(adjs)), axis=0), jnp.stack(ts, axis=0), pre_adj_info

    def actor_loss(self, batch, grad_params, rng):
        """Compute the policy learning loss and diagnostics."""
        batch_actions = batch['actions'].reshape(batch['actions'].shape[0], -1)[..., :self.config["ac_action_dim"]]
        batch_size, action_dim = batch_actions.shape
        rng, x_rng, t_rng, adj_rng = jax.random.split(rng, 4)

        # BC flow-matching loss.
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch_actions
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_slow')(batch['observations'], x_t, t, params=grad_params)
        flow_loss = jnp.mean(jnp.square(pred - vel).mean(axis=-1) * batch["valid"][..., -1])

        actor_slow = self.network.select("target_actor_slow" if self.config["target_actor"] else "actor_slow")

        # Adjoint-matching
        xs, adjs, ts, pre_adj_info = self.adj_matching(batch["observations"], adj_rng)
        h = 1 / self.config["flow_steps"]
        sigmas = jnp.sqrt(2 * (1 - ts + h) / (ts + h))

        observations = jnp.repeat(batch["observations"][None], self.config["flow_steps"], axis=0)
        vf_fine = self.network.select("actor_fast")(observations, xs, ts, params=grad_params)
        vf_base = actor_slow(observations, xs, ts)

        if self.config["residual"]:
            adj_loss = jnp.sum(jnp.square(vf_fine * 2 / sigmas + sigmas * adjs), axis=-1)
        else:
            adj_loss = jnp.sum(jnp.square((vf_fine - vf_base) * 2 / sigmas + sigmas * adjs), axis=-1)

        adj_loss = jnp.mean(jnp.sum(adj_loss, axis=0))

        actor_loss = flow_loss + adj_loss
        return actor_loss, {'flow_loss': flow_loss, 'adj_loss': adj_loss, **pre_adj_info}

    # Optimization.

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Combine the enabled critic and policy losses with logging metrics."""
        info = {}
        rng = rng if rng is not None else self.rng

        rng, actor_rng, action_critic_rng, chunk_critic_rng = jax.random.split(rng, 4)

        if self.config["use_chunk_critic"]:
            chunk_critic_loss, chunk_critic_info = self.chunk_critic_loss(batch, grad_params, chunk_critic_rng)
            for k, v in chunk_critic_info.items():
                info[f'chunk_critic/{k}'] = v

        action_critic_loss, action_critic_info = self.action_critic_loss(batch, grad_params, action_critic_rng)
        for k, v in action_critic_info.items():
            info[f'action_critic/{k}'] = v

        actor_loss, actor_info = self.actor_loss(batch, grad_params, actor_rng)
        for k, v in actor_info.items():
            info[f'actor/{k}'] = v

        loss = (chunk_critic_loss if self.config["use_chunk_critic"] else 0) + action_critic_loss + actor_loss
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
        agent.target_update(new_network, 'action_critic')
        if agent.config["target_actor"]:
            agent.target_update(new_network, 'actor_slow')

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
    def compute_flow_actions(self, observations, noises):
        actions = noises
        actor_slow = self.network.select("actor_slow")
        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            if self.config["residual"]:
                vels = self.network.select("actor_fast")(observations, actions, t) + actor_slow(observations, actions, t)
            elif self.config["inv_temp"] == 0.:
                vels = actor_slow(observations, actions, t)
            else:
                vels = self.network.select("actor_fast")(observations, actions, t)
            actions = actions + vels / self.config['flow_steps']

        actions = jnp.clip(actions, -1, 1)
        return actions

    @partial(jax.jit, static_argnames="best_of_n_override")
    def sample_actions(
        self,
        observations,
        rng=None,
        best_of_n_override=None,
    ):
        """Return actions using the configured policy and candidate-selection rule."""
        seed = rng if rng is not None else self.rng

        def sample_fn(key):
            noises = jax.random.normal(key, (*observations.shape[: -len(self.config['ob_dims'])], self.config['ac_action_dim']))
            return self.compute_flow_actions(observations, noises)

        def score_fn(actions):
            if self.config["q_agg"] == "mean":
                q = self.network.select("action_critic")(observations, actions=actions).mean(axis=0)
            elif self.config["q_agg"] == "min":
                q = self.network.select("action_critic")(observations, actions=actions).min(axis=0)
            return q

        bfn_sample_fn = apply_bfn(sample_fn, score_fn, self.config["best_of_n"] if best_of_n_override is None else best_of_n_override)
        return bfn_sample_fn(seed)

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

        ex_action_chunks = jnp.concatenate([ex_actions] * config["horizon_length"], axis=-1)
        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape
        action_dim = ex_actions.shape[-1]

        ac_action_dim = config["policy_execution_horizon"] * action_dim
        ex_action_low_chunks = ex_action_chunks[..., :ac_action_dim]

        # Define critic (DQC) and actor (QAM) networks.
        chunk_critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
        )
        value_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=1,
        )
        action_critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
        )
        target_action_critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['layer_norm'],
            num_ensembles=config['num_qs'],
        )
        actor_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            action_dim=ac_action_dim,
            layer_norm=config['actor_layer_norm'],
        )

        network_info = dict(
            action_critic=(action_critic_def, (ex_observations, ex_action_low_chunks)),
            target_action_critic=(target_action_critic_def, (ex_observations, ex_action_low_chunks)),
            actor_slow=(copy.deepcopy(actor_def), (ex_observations, ex_action_low_chunks, ex_times)),
            target_actor_slow=(copy.deepcopy(actor_def), (ex_observations, ex_action_low_chunks, ex_times)),
            actor_fast=(copy.deepcopy(actor_def), (ex_observations, ex_action_low_chunks, ex_times)),
        )
        if config["use_chunk_critic"]:
            network_info.update(dict(chunk_critic=(chunk_critic_def, (ex_observations, ex_action_chunks))))
        network_info.update(dict(value=(value_def, (ex_observations))))

        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}

        network_def = ModuleDict(networks)

        if config["clip_grad"]:
            network_tx = optax.chain(optax.clip_by_global_norm(max_norm=1.0),  # clip grad norm
                optax.adam(learning_rate=config["lr"]))
        else:
            network_tx = optax.adam(learning_rate=config["lr"])
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)

        params = network.params
        params['modules_target_action_critic'] = params['modules_action_critic']
        params['modules_target_actor_slow'] = params['modules_actor_slow']

        config['ob_dims'] = ob_dims
        config["action_dim"] = action_dim
        config["ac_action_dim"] = ac_action_dim

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


# Configuration.

def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='qam_dqc',  # Agent registry name.
            lr=3e-4,  # Learning rate.

            ob_dims=ml_collections.config_dict.placeholder(list),  # Observation shape; inferred during creation.
            action_dim=ml_collections.config_dict.placeholder(int),  # Action dimension; inferred during creation.

            batch_size=256,  # Training batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Policy network hidden dimensions.
            value_hidden_dims=(512, 512, 512, 512),  # Critic network hidden dimensions.
            layer_norm=True,  # Whether to use layer normalization in the critic.
            actor_layer_norm=False,  # Whether to use layer normalization in the policy.

            discount=0.999,  # Reward discount factor.
            tau=0.005,  # Target-network update rate.
            num_qs=2,  # Number of Q-critic ensemble members.
            q_agg='mean',  # Aggregation function for Q values
            flow_steps=10,  # Flow-integration or backward-adjoint steps; see the policy overview.

            # DQC horizon parameters
            use_chunk_critic=True,  # Whether or not to use a separate chunked critic
            horizon_length=5,  # Critic backup horizon; overridden by main.py.
                                         #   Same as the critic chunk size if use_chunk_critic is True.
            policy_execution_horizon=1,  # Number of actions produced for execution per policy call.

            # DQC backup and distillation parameters
            distill_method="expectile",  # Implicit maximization loss for training the distilled critic
            kappa_d=0.5,  # Implicit coefficient for distillation

            implicit_backup_type="quantile",  # Implicit maximization loss for implicit value backup
            kappa_b=0.9,  # Implicit value backup coefficient

            best_of_n=32,  # Number of policy candidates for critic-based selection.

            # QAM actor (adjoint-matching) parameters
            inv_temp=0.3,  # Inverse temperature scaling critic-gradient guidance.
            target_actor=True,
            residual=False,
            clip_adj=True,
            clip_grad=True,
            use_target_grad=True,
        )
    )
    return config
