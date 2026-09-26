"""QAM SDE training with endpoint critic gradients.

Critic learning: Expected-return Q-learning with a horizon_length-step TD backup.
Policy learning: SDE training rollouts with one terminal Q gradient shared along the trajectory.
    No backward adjoints; diffusion weighting is retained.
Horizons: action_chunking selects full-horizon actions or one action; the TD backup still spans
    horizon_length transitions.
Action sampling: Integrate the policy ODE and select best_of_n candidates using Q.
Implementation: Standalone no-adjoint ablation; critic and optimizer structure follow QAM.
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


class QAMSDEEndpointAgent(flax.struct.PyTreeNode):
    """QAM SDE training with a shared rollout-endpoint critic gradient."""

    # Agent state.
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    # Critic learning.

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic learning loss and diagnostics."""
        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        else:
            batch_actions = batch["actions"][..., 0, :]

        next_actions = self.sample_actions(batch['next_observations'][..., -1, :], rng=rng)
        next_actions = jnp.clip(next_actions, -1, 1)
        next_qs = self.network.select('target_critic')(batch['next_observations'][..., -1, :], next_actions)
        next_q = next_qs.mean(axis=0)

        target_q = batch['rewards'][..., -1] + \
            (self.config['discount'] ** self.config["horizon_length"]) * batch['masks'][..., -1] * next_q

        q = self.network.select('critic')(batch['observations'], batch_actions, params=grad_params)
        critic_loss = (jnp.square(q - target_q) * batch['valid'][..., -1]).mean()

        total_loss = critic_loss
        return total_loss, {
            'critic_loss': critic_loss,
            'q_mean': q.mean(),
            'q_max': q.max(),
            'q_min': q.min(),
        }

    # Policy learning.

    @partial(jax.jit, static_argnames=("flow_steps"))
    def qgf_rollout(self, obs, rng, flow_steps=None):
        """Sample the intermediate states used to train the guided field.

        As in QAM, the probability-flow ODE is converted to an equivalent
        forward SDE. Unlike QAM, no adjoint trajectory is constructed.
        """
        flow_steps = self.config["flow_steps"] if flow_steps is None else flow_steps

        action_dim = self.config["action_dim"] * (
            self.config["horizon_length"] if self.config["action_chunking"] else 1
        )
        # Match QAM's random-number handling so the ablation changes only
        # the terminal critic-gradient estimate.
        x = jax.random.normal(rng, shape=obs.shape[:-1] + (action_dim,))

        actor_beta = self.network.select(
            "target_actor_beta" if self.config["target_actor"] else "actor_beta"
        )
        actor_theta = self.network.select("actor_theta")

        h = 1 / flow_steps
        xs = []
        ts = []
        for i, key in zip(range(flow_steps), jax.random.split(rng, flow_steps)):
            t = i / flow_steps * jnp.ones_like(x[..., 0:1])
            xs.append(x)
            ts.append(t)

            sigma = jnp.sqrt(2 * (1 - t + h) / (t + h))
            noise = jax.random.normal(key, x.shape)
            if i != flow_steps - 1:
                v = actor_theta(obs, x, t)
                x = x + h * (2 * v - x / (t + h)) + jnp.sqrt(h) * sigma * noise
            else:  # Keep the terminal step deterministic, as in QAM's SDE sampler.
                x = x + h * actor_beta(obs, x, t)

        return jnp.stack(xs, axis=0), jnp.stack(ts, axis=0), x

    def actor_loss(self, batch, grad_params, rng):
        """Compute the policy learning loss and diagnostics."""
        if self.config["action_chunking"]:
            batch_actions = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        else:
            batch_actions = batch["actions"][..., 0, :]

        batch_size, action_dim = batch_actions.shape
        _, x_rng, t_rng, qgf_rng = jax.random.split(rng, 4)

        # Train v_beta with the behavioral flow-matching objective.
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch_actions
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select("actor_beta")(
            batch["observations"], x_t, t, params=grad_params
        )
        flow_loss = jnp.mean(
            jnp.square(pred - vel).mean(axis=-1) * batch["valid"][..., -1]
        )
        actor_loss = flow_loss

        actor_beta = self.network.select(
            "target_actor_beta" if self.config["target_actor"] else "actor_beta"
        )

        # Sample noisy intermediate actions from the current guided flow.
        xs, ts, rollout_terminal_action = self.qgf_rollout(
            batch["observations"], qgf_rng
        )
        h = 1 / self.config["flow_steps"]
        sigmas = jnp.sqrt(2 * (1 - ts + h) / (ts + h))
        observations = jnp.repeat(
            batch["observations"][None], self.config["flow_steps"], axis=0
        )
        vf_beta = actor_beta(observations, xs, ts)

        critic_network = (
            "target_critic" if self.config["use_target_grad"] else "critic"
        )

        # Match QAM's critic query, including differentiating through clipping.
        def critic_values(critic_observations, actions):
            if self.config["clip_adj"]:
                actions = jnp.clip(actions, -1.0, 1.0)
            return self.network.select(critic_network)(
                critic_observations, actions
            )

        # Evaluate Q once at the complete forward rollout's terminal
        # action, then use that same gradient at every intermediate time.
        critic_query_actions = rollout_terminal_action
        critic_observations = batch["observations"]

        def terminal_q(actions):
            qs = critic_values(critic_observations, actions)
            return qs.mean(axis=0).sum()

        terminal_grad = jax.grad(terminal_q)(critic_query_actions)
        critic_grads = jnp.broadcast_to(terminal_grad, xs.shape)

        # Use QAM's sign convention and exact sigma-weighted regression
        # loss, but do not propagate these estimates through flow Jacobians.
        # Since adj = -grad(Q) / tau, the induced velocity target ascends Q.
        adjs = jax.lax.stop_gradient(
            -self.config["inv_temp"] * critic_grads
        )
        vf_theta = self.network.select("actor_theta")(
            observations, xs, ts, params=grad_params
        )
        adj_loss = jnp.sum(
            jnp.square(
                (vf_theta - vf_beta) * 2 / sigmas + sigmas * adjs
            ),
            axis=-1,
        )
        qgf_loss = jnp.mean(jnp.sum(adj_loss, axis=0))

        guided_component = vf_theta - vf_beta
        info = {
            "qgf_loss": qgf_loss,
            "qgf_q_mean": critic_values(
                critic_observations, critic_query_actions
            ).mean(),
            "adj_max": jnp.abs(adjs).max(),
            "adj_std": jnp.abs(adjs).std(),
            "adj_mean": jnp.abs(adjs).mean(),
            "critic_grad_max": jnp.abs(critic_grads).max(),
            "critic_grad_std": jnp.abs(critic_grads).std(),
            "critic_grad_mean": jnp.abs(critic_grads).mean(),
            "guidance_alignment": jnp.mean(
                jnp.sum(guided_component * critic_grads, axis=-1)
            ),
        }

        return actor_loss + qgf_loss, {
            "flow_loss": flow_loss,
            "fast_loss": qgf_loss,
            **info,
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
        agent.target_update(new_network, 'actor_beta')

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
        action_dim = self.config['action_dim'] * \
                        (self.config['horizon_length'] if self.config["action_chunking"] else 1)
        noises = jax.random.normal(
            rng,
            (
                *observations.shape[: -len(self.config['ob_dims'])],  # batch_size
                self.config["best_of_n"], action_dim
            ),
        )
        observations = jnp.repeat(observations[..., None, :], self.config["best_of_n"], axis=-2)

        if self.config["inv_temp"] == 0.:
            actions = self.compute_flow_actions(observations, noises, model="beta")
        else:
            actions = self.compute_flow_actions(observations, noises, model="theta")
        actions = jnp.clip(actions, -1, 1)

        # best-of-n sampling
        q = self.network.select("critic")(observations, actions).mean(axis=0)
        indices = jnp.argmax(q, axis=-1)

        bshape = indices.shape
        indices = indices.reshape(-1)
        bsize = len(indices)
        actions = jnp.reshape(actions, (-1, self.config["best_of_n"], action_dim))[jnp.arange(bsize), indices, :].reshape(
            bshape + (action_dim,))

        return actions

    @partial(jax.jit, static_argnames="model")
    def compute_flow_actions(
        self,
        observations,
        noises,
        model="beta",
    ):
        actions = noises
        networks = [self.network.select(f'actor_{m}') for m in model.split(",")]

        for i in range(self.config['flow_steps']):
            t = jnp.full((*observations.shape[:-1], 1), i / self.config['flow_steps'])
            vels = sum([network(observations, actions, t) for network in networks])

            actions = actions + vels / self.config['flow_steps']

        actions = jnp.clip(actions, -1, 1)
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
        """Create networks, optimizer state, and the agent configuration."""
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

        critic_def = Value(
            hidden_dims=config['value_hidden_dims'],
            layer_norm=config['value_layer_norm'],
            num_ensembles=config['num_qs'],
        )
        actor_def = ActorVectorField(
            hidden_dims=config['actor_hidden_dims'],
            layer_norm=config['actor_layer_norm'],
            action_dim=full_action_dim,
        )

        network_info = dict(
            critic=(critic_def, (ex_observations, full_actions)),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, full_actions)),
            actor_beta=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
            target_actor_beta=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
            actor_theta=(copy.deepcopy(actor_def), (ex_observations, full_actions, ex_times)),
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
        params['modules_target_actor_beta'] = params['modules_actor_beta']
        # actor_theta remains independently initialized, matching QAM's
        # independently initialized actor_fast field.

        config['ob_dims'] = ob_dims
        config['action_dim'] = action_dim

        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


# Configuration.

def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='qam_sde_endpoint',  # Agent registry name.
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

            best_of_n=32,  # Number of policy candidates for critic-based selection.

            # Main hyperparameter(s)
            inv_temp=0.3,  # Inverse temperature scaling critic-gradient guidance.

            # Other variants/hyperparamter(s)
            target_actor=True,
            clip_adj=True,
            clip_grad=True,
            use_target_grad=True,
        )
    )
    return config
