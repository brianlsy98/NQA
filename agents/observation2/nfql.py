"""Noise-conditioned Flow Q-Learning (NFQL).

Critic learning: Noise-conditioned Q and expectile Z with a horizon_length-step TD backup.
Policy learning: FQL BC flow matching and one-step distillation, maximizing a sampled noisy Q;
    no FAN anchoring penalty or additional Z actor objective.
Horizons: action_chunking selects full-horizon actions or one action; the TD backup still spans
    horizon_length transitions.
Action sampling: Use the FQL one-step actor; this variant does not perform best-of-N selection.
Implementation: Inherits FQL optimization, action sampling, and BC-flow integration; overrides
    losses and network initialization.
"""

import copy

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from agents.fql import FQLAgent
from utils.flax_utils import ModuleDict, TrainState
from utils.networks import ActorVectorField, Value


class NFQLAgent(FQLAgent):
    """Noise-conditioned TD(H), or QC(H) when action_chunking=True.

    Both modes use H-step backups. The policy executes one action for TD and
    H actions for QC. Update, sampling, and BC flow integration inherit FQL.
    """

    # Batch preparation.

    @staticmethod
    def _actions(actions, config):
        if config["action_chunking"]:
            return actions.reshape(actions.shape[:-2] + (-1,))
        return actions[..., 0, :]

    # Critic learning.

    def critic_loss(self, batch, grad_params, rng):
        """Compute the critic learning loss and diagnostics."""
        actions = self._actions(batch["actions"], self.config)
        next_obs = batch["next_observations"][..., -1, :]
        rng, noise_rng = jax.random.split(rng)
        noise = jax.random.normal(noise_rng, actions.shape)
        # The very same noise conditions Q and generates the next policy action.
        # Use FQL's deployed one-step policy, not its BC flow teacher.
        next_actions = self.network.select("actor_onestep_flow")(next_obs, noise)
        next_actions = jnp.clip(next_actions, -1, 1)
        next_zs = self.network.select("critic_z")(next_obs, next_actions)
        next_z = (next_zs.min(axis=0) if self.config["q_agg"] == "min"
                  else next_zs.mean(axis=0))
        # sample_sequence already provides cumulative discounted rewards.
        target = (batch["rewards"][..., -1]
                  + self.config["discount"] ** self.config["horizon_length"]
                  * batch["masks"][..., -1] * next_z)
        target = jax.lax.stop_gradient(target)
        q = self.network.select("critic")(
            batch["observations"], jnp.concatenate((actions, noise), axis=-1),
            params=grad_params,
        )
        valid = batch["valid"][..., -1]
        q_loss = (jnp.square(q - target) * valid).mean()

        rng, z_rng = jax.random.split(rng)
        z_noise = jax.random.normal(z_rng, actions.shape)
        target_z = self.network.select("target_critic")(
            batch["observations"], jnp.concatenate((actions, z_noise), axis=-1),
        ).mean(axis=0)
        z = self.network.select("critic_z")(
            batch["observations"], actions, params=grad_params,
        )
        diff = jax.lax.stop_gradient(target_z) - z
        weight = jnp.where(diff >= 0, self.config["expectile"],
                           1 - self.config["expectile"])
        z_loss = (weight * jnp.square(diff) * valid).mean()
        loss = q_loss + z_loss
        return loss, {
            "critic_loss": loss, "q_loss": q_loss, "z_loss": z_loss,
            "q_mean": q.mean(), "q_max": q.max(), "q_min": q.min(),
            "z_mean": z.mean(), "z_max": z.max(), "z_min": z.min(),
        }

    # Policy learning.

    def actor_loss(self, batch, grad_params, rng):
        """Compute the policy learning loss and diagnostics."""
        actions = self._actions(batch["actions"], self.config)
        batch_size, action_dim = actions.shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)
        x0 = jax.random.normal(x_rng, actions.shape)
        t = jax.random.uniform(t_rng, (batch_size, 1))
        xt = (1 - t) * x0 + t * actions
        pred = self.network.select("actor_bc_flow")(
            batch["observations"], xt, t, params=grad_params,
        )
        flow_error = jnp.square(pred - (actions - x0))
        if self.config["action_chunking"]:
            flow_error = flow_error.reshape(
                batch_size, self.config["horizon_length"], self.config["action_dim"],
            ) * batch["valid"][..., None]
        bc_flow_loss = flow_error.mean()

        # Identical FQL teacher, actor noise, and distillation coefficient.
        rng, noise_rng = jax.random.split(rng)
        noise = jax.random.normal(noise_rng, (batch_size, action_dim))
        target_actions = self.compute_flow_actions(batch["observations"], noise)
        actor_actions = self.network.select("actor_onestep_flow")(
            batch["observations"], noise, params=grad_params,
        )
        distill_loss = jnp.square(actor_actions - target_actions).mean()
        actor_actions = jnp.clip(actor_actions, -1, 1)
        # Return noise is independent of the noise that generated this action.
        _, q_rng = jax.random.split(rng)
        q_noise = jax.random.normal(q_rng, actor_actions.shape)
        q = self.network.select("critic")(
            batch["observations"], jnp.concatenate((actor_actions, q_noise), axis=-1),
        ).mean(axis=0)
        q_loss = -q.mean()
        if self.config["normalize_q_loss"]:
            q_loss *= jax.lax.stop_gradient(1 / jnp.abs(q).mean())
        loss = bc_flow_loss + self.config["alpha"] * distill_loss + q_loss
        return loss, {
            "actor_loss": loss, "bc_flow_loss": bc_flow_loss,
            "distill_loss": distill_loss, "q_loss": q_loss,
        }

    # Initialization.

    @classmethod
    def create(cls, seed, ex_observations, ex_actions, config):
        """Create networks, optimizer state, and the agent configuration."""
        horizon = config["horizon_length"]
        chunking = config["action_chunking"]
        if not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 1:
            raise ValueError("horizon_length must be a positive integer")
        if config["actor_type"] != "distill-ddpg":
            raise ValueError("Observation 2 requires FQL's distill-ddpg policy learning")
        if not 0 < config["expectile"] < 1:
            raise ValueError("expectile must be strictly between 0 and 1")

        rng, init_rng = jax.random.split(jax.random.PRNGKey(seed))
        actions = (jnp.concatenate([ex_actions] * horizon, axis=-1)
                   if chunking else ex_actions)
        full_action_dim = actions.shape[-1]
        times = ex_actions[..., :1]
        critic = Value(
            hidden_dims=config["value_hidden_dims"], layer_norm=config["layer_norm"],
            num_ensembles=config["num_qs"],
        )
        critic_z = Value(
            hidden_dims=config["value_hidden_dims"], layer_norm=config["layer_norm"],
            num_ensembles=config["num_zs"],
        )
        actor_bc = ActorVectorField(
            hidden_dims=config["actor_hidden_dims"], action_dim=full_action_dim,
            layer_norm=config["actor_layer_norm"],
            use_fourier_features=config["use_fourier_features"],
            fourier_feature_dim=config["fourier_feature_dim"],
        )
        actor_onestep = ActorVectorField(
            hidden_dims=config["actor_hidden_dims"], action_dim=full_action_dim,
            layer_norm=config["actor_layer_norm"],
        )
        noisy_actions = jnp.concatenate((actions, actions), axis=-1)
        network_info = {
            "actor_bc_flow": (actor_bc, (ex_observations, actions, times)),
            "actor_onestep_flow": (actor_onestep, (ex_observations, actions)),
            "critic": (critic, (ex_observations, noisy_actions)),
            "target_critic": (copy.deepcopy(critic), (ex_observations, noisy_actions)),
            "critic_z": (critic_z, (ex_observations, actions)),
        }
        network_def = ModuleDict({k: v[0] for k, v in network_info.items()})
        params = network_def.init(
            init_rng, **{k: v[1] for k, v in network_info.items()},
        )["params"]
        params["modules_target_critic"] = params["modules_critic"]
        if config["weight_decay"] > 0:
            tx = optax.adamw(config["lr"], weight_decay=config["weight_decay"])
        else:
            tx = optax.adam(config["lr"])
        network = TrainState.create(network_def, params, tx=tx)
        config["ob_dims"] = ex_observations.shape
        config["action_dim"] = ex_actions.shape[-1]
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))


# Configuration.

def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='nfql',  # Agent registry name.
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
            q_agg='mean',

            # Noise-conditioned critic and policy horizons
            horizon_length=5,  # Critic backup horizon; overridden by main.py.
            action_chunking=True,  # Use action chunks rather than single-action conditioning.
            num_zs=2,  # Number of Z-critic ensemble members.
            expectile=0.9,  # Expectile for auxiliary value regression.

            # FQL policy learning
            actor_type='distill-ddpg',
            alpha=100.0,  # Task-specific value is passed by the observation launcher.
            flow_steps=10,  # Flow-integration or backward-adjoint steps; see the policy overview.
            normalize_q_loss=False,
            best_of_n=32,
            use_fourier_features=False,
            fourier_feature_dim=64,
            weight_decay=0.0,
        )
    )
    return config
