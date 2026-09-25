import copy
from typing import Any
from functools import partial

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


class QAMNQCAgent(flax.struct.PyTreeNode):
    """QAM with n-step noise-conditioned Q-learning, optionally chunk-conditioned.

    action_chunking=True: Q(s, a_0, ..., a_{H-1}, noise) (NQC).
    action_chunking=False: Q(s, a_0, noise) (n-step NQL).
    Both retain the H-step reward and gamma**H continuation value.
    The actor and auxiliary Z critic use action_horizon_length independently;
    unchunked NQL requires this policy horizon to be 1.
    """

    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def expectile_loss(adv, diff, expectile, power=2):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**power)

    ########## Noise-conditioned Q-chunking critic ##########

    @staticmethod
    def _critic_actions(actions, config):
        """Select critic conditioning; legacy configs default to chunking."""
        if not config.get("action_chunking", True):
            return actions[..., 0, :]
        return actions.reshape(actions.shape[:-2] + (-1,))

    def critic_loss(self, batch, grad_params, rng):
        batch_action_chunks = self._critic_actions(batch["actions"], self.config)
        batch_actions = batch["actions"][..., :self.config["action_horizon_length"], :]
        batch_actions = jnp.reshape(batch_actions, (batch_actions.shape[0], -1))                 # (B, action_dim * action_horizon_length)

        noise_rng, rng = jax.random.split(rng, 2)
        noises = jax.random.normal(noise_rng, batch_actions.shape)
        next_obs = batch['next_observations'][..., -1, :]
        next_actions = self.compute_flow_actions(next_obs, noises)

        ### Q
        next_zs = self.network.select('critic_z')(next_obs, next_actions)
        next_z = next_zs.mean(axis=0)

        target_q = batch['rewards'][..., -1] + \
            (self.config['discount'] ** self.config["horizon_length"]) * batch['masks'][..., -1] * next_z

        q = self.network.select('critic')(
            batch['observations'], jnp.concatenate((batch_action_chunks, noises), axis=-1), params=grad_params
        )
        critic_loss = (jnp.square(q - target_q) * batch['valid'][..., -1]).mean()

        ### Z
        z = self.network.select('critic_z')(batch['observations'], batch_actions, params=grad_params)
        n_rng, rng = jax.random.split(rng)
        n = jax.random.normal(n_rng, batch_actions.shape)
        target_zs = self.network.select('target_critic')(
            batch['observations'], jnp.concatenate((batch_action_chunks, n), axis=-1)
        )
        target_z = target_zs.mean(axis=0)
        critic_z_loss = (
            self.expectile_loss(target_z - z, target_z - z, expectile=self.config["expectile"])
            * batch['valid'][..., -1]
        ).mean()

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

    ########## QAM actor ##########

    @partial(jax.jit, static_argnames=("flow_steps"))
    def adj_matching(self, obs, rng, flow_steps=None):
        flow_steps = self.config["flow_steps"] if flow_steps is None else flow_steps

        action_dim = self.config['action_dim']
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

        # Compute the Z-critic's action gradient as the adjoint state initialization.
        # (critic_z has no target counterpart in NQC, so it always supplies the raw gradient.)
        if self.config['clip_adj']:
            grad_fn = jax.grad(lambda x, y: self.network.select("critic_z")(x, jnp.clip(y, -1., 1.)).mean(axis=0).sum(), 1)
        else:
            grad_fn = jax.grad(lambda x, y: self.network.select("critic_z")(x, y).mean(axis=0).sum(), 1)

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
        batch_actions = batch["actions"][..., :self.config["action_horizon_length"], :]
        batch_actions = jnp.reshape(batch_actions, (batch_actions.shape[0], -1))
        batch_size, action_dim = batch_actions.shape
        rng, x_rng, t_rng, adj_rng = jax.random.split(rng, 4)

        ## BC flow-matching loss.
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch_actions
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_slow')(batch['observations'], x_t, t, params=grad_params)
        flow_loss = jnp.mean(jnp.square(pred - vel).mean(axis=-1) * batch["valid"][..., -1])

        actor_slow = self.network.select("target_actor_slow" if self.config["target_actor"] else "actor_slow")

        ## Adjoint-matching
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

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        """Compute the total loss."""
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
        """Update the target network."""
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @staticmethod
    def _update(agent, batch):
        """Update the agent and return a new agent with information dictionary."""
        new_rng, rng = jax.random.split(agent.rng)

        def loss_fn(grad_params):
            return agent.total_loss(batch, grad_params, rng=rng)

        new_network, info = agent.network.apply_loss_fn(loss_fn=loss_fn)
        agent.target_update(new_network, 'critic')
        if agent.config["target_actor"]:
            agent.target_update(new_network, 'actor_slow')

        return agent.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update(self, batch):
        return self._update(self, batch)

    @jax.jit
    def batch_update(self, batch):
        """Update the agent with a batch of batches."""
        agent, infos = jax.lax.scan(self._update, self, batch)
        return agent, jax.tree_util.tree_map(lambda x: x.mean(), infos)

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
        """Sample actions using best-of-N rejection sampling, scored by the Z-critic."""
        seed = rng if rng is not None else self.rng

        def sample_fn(key):
            noises = jax.random.normal(key, (*observations.shape[: -len(self.config['ob_dims'])], self.config['action_dim']))
            return self.compute_flow_actions(observations, noises)

        def score_fn(actions):
            return self.network.select("critic_z")(observations, actions).mean(axis=0)

        bfn_sample_fn = apply_bfn(sample_fn, score_fn, self.config["best_of_n"] if best_of_n_override is None else best_of_n_override)
        return bfn_sample_fn(seed)

    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        horizon = config["horizon_length"]
        policy_horizon = config["action_horizon_length"]
        if not 1 <= policy_horizon <= horizon:
            raise ValueError("Require 1 <= action_horizon_length <= horizon_length")
        if not config.get("action_chunking", True) and policy_horizon != 1:
            raise ValueError("Unchunked NQL requires action_horizon_length=1")
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape
        action_chunks = cls._critic_actions(
            jnp.stack([ex_actions] * config["horizon_length"], axis=-2), config
        )
        actions = jnp.concatenate([ex_actions] * config["action_horizon_length"], axis=-1)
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
        actor_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            layer_norm=config['actor_layer_norm'],
            action_dim=action_dim,
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, jnp.concatenate((action_chunks, actions), axis=-1))),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, jnp.concatenate((action_chunks, actions), axis=-1))),
            critic_z=(critic_z_def, (ex_observations, actions)),
            actor_slow=(copy.deepcopy(actor_def), (ex_observations, actions, ex_times)),
            target_actor_slow=(copy.deepcopy(actor_def), (ex_observations, actions, ex_times)),
            actor_fast=(copy.deepcopy(actor_def), (ex_observations, actions, ex_times)),
        )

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
        params['modules_target_critic'] = params['modules_critic']
        params['modules_target_actor_slow'] = params['modules_actor_slow']

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='qam_nqc',  # Agent name.
            ob_dims=ml_collections.config_dict.placeholder(list),   # Observation dimensions (will be set automatically).
            action_dim=ml_collections.config_dict.placeholder(int), # Action dimension (will be set automatically).

            ## Common hyperparamters
            lr=3e-4,                  # Learning rate.
            batch_size=256,           # Batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            actor_layer_norm=False,
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            value_layer_norm=True,
            discount=0.99,            # Discount factor.
            tau=0.005,                # Target network update rate.

            ## Noise-conditioned Q-chunking hyperparameters
            horizon_length=5,  # Critic chunk length; overridden by main.py's --horizon_length.
            action_chunking=True,    # False: n-step NQL; True: noise-conditioned Q-chunking.
            num_qs=2,                 # Critic ensemble size
            num_zs=2,                 # Critic ensemble size
            expectile=0.9,            # Expectile for critic Z regression
            action_horizon_length=1,  # Action chunking length for actor input

            ## QAM (adjoint-matching) actor hyperparameters
            flow_steps=10,             # Number of flow steps.
            inv_temp=0.3,              # Inverse temperature that controls the influence of Q for QAM
            target_actor=True,
            residual=False,
            clip_adj=True,
            clip_grad=True,
            best_of_n=32,              # Best-of-N rejection sampling for policy extraction.
        )
    )
    return config
