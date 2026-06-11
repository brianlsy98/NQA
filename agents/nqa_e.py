import copy
from typing import Any

import flax
import jax
import jax.numpy as jnp
import ml_collections
import optax

from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.networks import ActorVectorField, Value

from functools import partial
from typing import Any
from utils.networks import MLP, TanhNormal, LogParam

def sg(x): return jax.lax.stop_gradient(x)

class NQAEAgent(flax.struct.PyTreeNode):
    """Noise-conditioned Q-Adjoint Matching."""

    rng: Any
    network: Any
    config: Any = nonpytree_field()
    
    @staticmethod
    def expectile_loss(adv, diff, expectile, power=2):
        """Compute the expectile loss."""
        weight = jnp.where(adv >= 0, expectile, (1 - expectile))
        return weight * (diff**power)
    
    def critic_loss(self, batch, grad_params, rng):
        batch_action_chunks = jnp.reshape(batch["actions"], (batch["actions"].shape[0], -1))
        batch_actions       = batch["actions"][..., 0, :]
        noise_rng, edit_rng, rng = jax.random.split(rng, 3)
        noises  = jax.random.normal(noise_rng, batch_actions.shape)
        next_actions = self.network.select('actor_one_step')(batch['next_observations'][..., -1, :], noises)
        next_actions = jnp.clip(next_actions, -1, 1)
        if self.config["edit_scale"] > 0.:  # if there is an edit policy, refine the action further
            edit_dist = self.network.select("edit_actor")(jnp.concatenate((batch['next_observations'][..., -1, :], next_actions), axis=-1))
            next_actions = next_actions + edit_dist.sample(seed=edit_rng) * self.config["edit_scale"]
            next_actions = jnp.clip(next_actions, -1, 1)

        ### Q        
        next_zs = self.network.select('critic_z')(batch['next_observations'][..., -1, :], next_actions)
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
        target_z = target_zs.mean(axis=0) - self.config["rho"] * target_zs.std(axis=0)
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
    

    @partial(jax.jit)
    def adjoint_matching_reverse(self, obs, xs, ts, terminal_adjoint):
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



    def repulsive_kernel(self, observations, actions, e_rng):
        e = jax.random.normal(e_rng, actions.shape)

        if self.config["kernel_type"].endswith("_e"):
            anchors = e
            base_type = self.config["kernel_type"][:-2]
        else:
            anchors = sg(self.network.select("actor_one_step")(observations, e))
            base_type = self.config["kernel_type"]

        dist = jnp.linalg.norm(actions - anchors, axis=-1, ord=self.config["kernel_p"])

        if base_type == "none":
            return jnp.zeros(())
        elif base_type == "neg_inv_norm":
            return (-1.0 / (dist + 1e-6))
        elif base_type == "log_norm":
            return jnp.log(dist + 1e-6)
        elif base_type == "rbf":
            return jnp.exp(-dist**2)
        else:
            raise NotImplementedError(f"Unsupported kernel type: {self.config['kernel_type']}")



    def actor_loss(self, batch, grad_params, rng):
        batch_actions = batch["actions"][..., 0, :]
    
        batch_size, action_dim = batch_actions.shape
        rng, x_rng, t_rng, e_rng, noise_rng, edit_rng = jax.random.split(rng, 6)

        ########## BC flow-matching loss.
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch_actions
        t   = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0

        pred = self.network.select('actor_bc_flow')(batch['observations'], x_t, t, params=grad_params)
        bc_flow_loss = jnp.mean(jnp.square(pred - vel).mean(axis=-1) * batch["valid"][..., -1])
        
        
        ########## Adjoint-matching
        # Action Sampling
        noise = jax.random.normal(noise_rng, (batch_size, action_dim))
        action = self.network.select("actor_one_step")(batch["observations"], noise, params=grad_params)
        action = jnp.clip(action, -1, 1)

        # Compute the adjoint states
        h = 1 / self.config["flow_steps"]
        ts = jnp.array([i * h * jnp.ones_like(noise[..., 0:1]) for i in range(self.config["flow_steps"])])
        ats = jnp.array([noise + h * (sg(action) - noise) * i for i in range(self.config["flow_steps"])])

        # Compute the critic's action gradient as the adjoint state initialization
        value_func = lambda s, a: (
            self.network.select("critic_z")(s, a).mean(axis=0) \
            + self.repulsive_kernel(s, a, e_rng)
        ).sum()
        grad_fn = jax.grad(value_func, argnums=1)

        adj = -grad_fn(batch['observations'], sg(action)) * self.config["inv_temp"]
        info = {
            "adj_max": jnp.abs(adj).max(),
            "adj_std": jnp.abs(adj).std(),
            "adj_mean": jnp.abs(adj).mean(),
        }

        adjs = self.adjoint_matching_reverse(batch["observations"], ats, ts, adj)
        
        h = 1 / self.config["flow_steps"]
        sigmas = jnp.sqrt(2 * (1 - ts + h) / (ts + h))

        observations = jnp.repeat(batch["observations"][None], self.config["flow_steps"], axis=0)
        vf_base = self.network.select("actor_bc_flow")(observations, ats, ts)
        
        # Compute the adjoint matching loss
        action_target = noise + vf_base - sigmas ** 2 * adjs / 2
        action_target = jnp.clip(action_target, -1, 1)
        adj_loss = jnp.sum(jnp.square(2 / sigmas * (action - action_target)), axis=-1)
        adj_loss = jnp.mean(jnp.sum(adj_loss, axis=0))


        actor_loss = bc_flow_loss + adj_loss


        if self.config["edit_scale"] > 0.:
            edit_base_rng, edit_rng = jax.random.split(edit_rng, 2)
            flow_actions = self.network.select("actor_one_step")(
                batch["observations"], jax.random.normal(edit_base_rng, (batch_size, action_dim)),
            )
            
            edit_dist = self.network.select('edit_actor')(
                jnp.concatenate((batch["observations"], flow_actions), axis=-1), params=grad_params
            )
            edit = edit_dist.sample(seed=edit_rng)
            edit_log_probs = edit_dist.log_prob(edit)
            
            edited_actions = flow_actions + edit * self.config["edit_scale"]
            
            # Edit policy loss.
            edited_actions = jnp.clip(edited_actions, -1, 1)
            qs = self.network.select(f'critic_z')(batch['observations'], actions=edited_actions)
            q = jnp.mean(qs, axis=0)
            edit_q_loss = -q.mean()

            edit_entropy_loss = (edit_log_probs * self.network.select('edit_alpha')()).mean()

            alpha = self.network.select('edit_alpha')(params=grad_params)
            entropy = -jax.lax.stop_gradient(edit_log_probs).mean()
            edit_alpha_loss = (alpha * (entropy - self.config['edit_target_entropy'])).mean()

            actor_loss += edit_q_loss + edit_entropy_loss + edit_alpha_loss

            info["edit_q_loss"] = edit_q_loss
            info["edit_entropy_loss"] = edit_entropy_loss
            info["edit_alpha_loss"] = edit_alpha_loss
            info["edit_entropy"] = entropy
            info["edit_alpha"] = alpha

        return actor_loss, {'bc_flow_loss': bc_flow_loss, "adj_loss": adj_loss, **info}

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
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
        new_target_params = jax.tree_util.tree_map(
            lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']),
            self.network.params[f'modules_{module_name}'],
            self.network.params[f'modules_target_{module_name}'],
        )
        network.params[f'modules_target_{module_name}'] = new_target_params

    @staticmethod
    def _update(agent, batch):
        new_rng, rng = jax.random.split(agent.rng)

        def loss_fn(grad_params):
            return agent.total_loss(batch, grad_params, rng=rng)

        new_network, info = agent.network.apply_loss_fn(loss_fn=loss_fn)
        agent.target_update(new_network, 'critic')

        return agent.replace(network=new_network, rng=new_rng), info

    @jax.jit
    def update(self, batch):
        return self._update(self, batch)
    
    @jax.jit
    def batch_update(self, batch):
        agent, infos = jax.lax.scan(self._update, self, batch)
        return agent, jax.tree_util.tree_map(lambda x: x.mean(), infos)

    @jax.jit
    def sample_actions(
        self,
        observations,
        rng,
    ):
        rng, edit_rng = jax.random.split(rng)
        
        action_dim = self.config['action_dim']
        noises = jax.random.normal(
            rng,
            (
                *observations.shape[: -len(self.config['ob_dims'])],  # batch_size
                action_dim
            ),
        )

        actions = self.network.select('actor_one_step')(observations, noises)
        actions = jnp.clip(actions, -1, 1)
        if self.config["edit_scale"] > 0.:  # if there is an edit policy, refine the action further
            edit_dist = self.network.select("edit_actor")(jnp.concatenate((observations, actions), axis=-1))
            actions = actions + edit_dist.sample(seed=edit_rng) * self.config["edit_scale"]
            actions = jnp.clip(actions, -1, 1)
        
        return actions


    @classmethod
    def create(
        cls,
        seed,
        ex_observations,
        ex_actions,
        config,
    ):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng, 2)

        ex_times = ex_actions[..., :1]
        ob_dims = ex_observations.shape
        action_dim = ex_actions.shape[-1]
        action_chunks = jnp.concatenate([ex_actions] * config["horizon_length"], axis=-1)
        
        if config['edit_target_entropy'] is None:
            config['edit_target_entropy'] = -config['edit_target_entropy_multiplier'] * action_dim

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
            critic=(critic_def, (ex_observations, jnp.concatenate((action_chunks, ex_actions), axis=-1))),
            target_critic=(copy.deepcopy(critic_def), (ex_observations, jnp.concatenate((action_chunks, ex_actions), axis=-1))),
            critic_z=(critic_z_def, (ex_observations, ex_actions)),
            actor_bc_flow=(copy.deepcopy(actor_bc_flow_def), (ex_observations, ex_actions, ex_times)),
            actor_one_step=(copy.deepcopy(actor_one_step_def), (ex_observations, ex_actions, None)),
        )

        if config["edit_scale"] > 0.:
            edit_actor_base_cls = partial(MLP, hidden_dims=config["actor_hidden_dims"], activate_final=True)
            edit_actor_def = TanhNormal(edit_actor_base_cls, action_dim)
            alpha_def = LogParam()

            network_info.update(dict(
                edit_actor=(edit_actor_def, jnp.concatenate((ex_observations, ex_actions), axis=-1)),
                edit_alpha=(alpha_def, ()),
            ))
        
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

def get_config():
    config = ml_collections.ConfigDict(
        dict(
            agent_name='nqa_e',  # Agent name.
            ob_dims=ml_collections.config_dict.placeholder(list),   # Observation dimensions (will be set automatically).
            action_dim=ml_collections.config_dict.placeholder(int), # Action dimension (will be set automatically).
            
            ## Common hyperparamters
            lr=3e-4,  # Learning rate.
            batch_size=256,  # Batch size.
            actor_hidden_dims=(512, 512, 512, 512),  # Actor network hidden dimensions.
            actor_layer_norm=False,
            value_hidden_dims=(512, 512, 512, 512),  # Value network hidden dimensions.
            value_layer_norm=True,
            
            ## Q-chunking hyperparameters
            horizon_length=ml_collections.config_dict.placeholder(int), # Will be set
            
            ## RL hyperparameters
            num_qs=10,      # Critic ensemble size
            num_zs=2,       # Critic ensemble size
            rho=0.5,        # Pessimistic backup
            expectile=0.9,  # Expectile for critic Z regression

            discount=0.99,  # Discount factor.
            tau=0.005,      # Target network update rate.
            flow_steps=10,  # Number of flow steps.
            
            ## Main hyperparameter(s)
            inv_temp=0.3,   # Inverse temperature that controls the influence of Q for RQA
            edit_scale=0.,  # If > 0 train an edit policy that refines the output of the RQA flow policy to maximize Q
            kernel_type="none",  # Type of repulsive kernel (none, neg_inv_norm, log_norm, neg_inv_norm_e, log_norm_e)
            kernel_p=2,     # p for the L-p norm used in the repulsive

            ## Other variants/hyperparamter(s)
            edit_target_entropy=ml_collections.config_dict.placeholder(float),  # Target entropy for edit policy (None for automatic tuning).
            edit_target_entropy_multiplier=0.5,  # Multiplier to dim(A) for target entropy (for edit policy).
        )
    )
    return config

