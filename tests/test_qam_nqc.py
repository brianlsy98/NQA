"""CPU smoke/regression tests: python -m unittest discover -s tests -p 'test_qam_nqc.py'."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from agents import agents
from agents.ablation.qam_nqc import QAMNQCAgent, get_config


def make_config(chunking=True, horizon=5, policy_horizon=1):
    config = get_config()
    config.action_chunking = chunking
    config.horizon_length = horizon
    config.policy_execution_horizon = policy_horizon
    config.actor_hidden_dims = (8, 8)
    config.value_hidden_dims = (8, 8)
    config.flow_steps = 2
    config.best_of_n = 2
    return config


def make_batch(horizon=5):
    return {
        "observations": jnp.ones((2, 3)),
        "actions": jnp.linspace(-0.8, 0.8, 2 * horizon * 2).reshape(2, horizon, 2),
        "next_observations": jnp.ones((2, horizon, 3)) * 0.5,
        # Like sample_sequence: these are cumulative discounted rewards.
        "rewards": jnp.broadcast_to(jnp.arange(1, horizon + 1), (2, horizon)),
        "masks": jnp.ones((2, horizon)),
        "valid": jnp.ones((2, horizon)),
    }


class QAMNQCTest(unittest.TestCase):
    def create_agent(self, **kwargs):
        return QAMNQCAgent.create(0, jnp.ones(3), jnp.ones(2), make_config(**kwargs))

    def assert_tree_close(self, left, right):
        for a, b in zip(jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)

    def test_defaults_and_registration(self):
        self.assertIs(agents["qam_nqc"], QAMNQCAgent)
        self.assertEqual(get_config().horizon_length, 5)
        self.assertTrue(get_config().action_chunking)
        self.assertEqual(get_config().expectile, 0.9)

    def test_input_selection_and_five_step_target(self):
        batch = make_batch()
        rng = jax.random.PRNGKey(12)
        for chunking in (False, True):
            with self.subTest(chunking=chunking):
                agent = self.create_agent(chunking=chunking)
                actions = agent._critic_actions(batch["actions"], agent.config)
                self.assertEqual(actions.shape, (2, 10 if chunking else 2))
                noise = jax.random.normal(jax.random.split(rng, 2)[0], (2, 2))
                next_obs = batch["next_observations"][:, -1]
                next_actions = agent.compute_flow_actions(next_obs, noise)
                next_z = agent.network.select("critic_z")(next_obs, next_actions).mean(0)
                target = batch["rewards"][:, -1] + agent.config["discount"] ** 5 * next_z
                q = agent.network.select("critic")(
                    batch["observations"], jnp.concatenate((actions, noise), -1)
                )
                _, info = agent.critic_loss(batch, agent.network.params, rng)
                np.testing.assert_allclose(info["critic_loss"], jnp.square(q - target).mean())

                changed = dict(batch, actions=batch["actions"].at[:, 1:].set(0.99))
                _, changed_info = agent.critic_loss(changed, agent.network.params, rng)
                if chunking:
                    self.assertFalse(np.isclose(info["critic_loss"], changed_info["critic_loss"]))
                else:
                    self.assert_tree_close(info, changed_info)

    def test_auxiliary_loss_masks_invalid_sequences(self):
        rng = jax.random.PRNGKey(12)
        for chunking, policy_horizon in ((False, 1), (True, 1), (True, 5)):
            with self.subTest(chunking=chunking, policy_horizon=policy_horizon):
                agent = self.create_agent(chunking=chunking, policy_horizon=policy_horizon)
                batch = make_batch()
                batch["valid"] = batch["valid"].at[1, 2:].set(0)

                # Independently calculate the masked expectile objective.
                policy_actions = batch["actions"][:, :policy_horizon].reshape(2, -1)
                z = agent.network.select("critic_z")(batch["observations"], policy_actions)
                remaining_rng = jax.random.split(rng, 2)[1]
                n_rng = jax.random.split(remaining_rng)[0]
                noise = jax.random.normal(n_rng, policy_actions.shape)
                target = agent.network.select("target_critic")(
                    batch["observations"],
                    jnp.concatenate((agent._critic_actions(batch["actions"], agent.config), noise), -1),
                ).mean(0)
                diff = target - z
                expected = (jnp.where(diff >= 0, 0.9, 0.1) * diff**2
                            * batch["valid"][:, -1]).mean()
                _, info = agent.critic_loss(batch, agent.network.params, rng)
                np.testing.assert_allclose(info["critic_z_loss"], expected, rtol=1e-5)

                def objective(params, data):
                    return agent.critic_loss(data, params, rng)[1]["critic_z_loss"]

                changed = dict(batch, actions=batch["actions"].at[1].set(0.99))
                self.assert_tree_close(
                    jax.value_and_grad(objective)(agent.network.params, batch),
                    jax.value_and_grad(objective)(agent.network.params, changed),
                )
                invalid = dict(batch, valid=jnp.zeros_like(batch["valid"]))
                loss, grads = jax.value_and_grad(objective)(agent.network.params, invalid)
                self.assertEqual(float(loss), 0.)
                for grad in jax.tree_util.tree_leaves(grads):
                    np.testing.assert_array_equal(grad, jnp.zeros_like(grad))

    def test_update_sampling_and_scan(self):
        for chunking, horizon, policy_horizon in ((False, 5, 1), (True, 5, 1), (True, 5, 2)):
            with self.subTest(chunking=chunking, policy_horizon=policy_horizon):
                agent = self.create_agent(chunking=chunking, horizon=horizon,
                                          policy_horizon=policy_horizon)
                batch = make_batch(horizon)
                updated, info = agent.update(batch)
                self.assertIsInstance(updated, QAMNQCAgent)
                for value in jax.tree_util.tree_leaves((updated.network.params, info)):
                    self.assertTrue(np.isfinite(value).all())
                self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(
                    jax.tree_util.tree_leaves(agent.network.params),
                    jax.tree_util.tree_leaves(updated.network.params))))
                for obs in (jnp.ones(3), jnp.ones((2, 3))):
                    actions = updated.sample_actions(obs, rng=jax.random.PRNGKey(1))
                    self.assertEqual(actions.shape, obs.shape[:-1] + (2 * policy_horizon,))
                    self.assertTrue(np.all(np.abs(actions) <= 1))
                _, scan_info = updated.batch_update(jax.tree_util.tree_map(lambda x: x[None], batch))
                self.assertTrue(all(np.isfinite(x).all() for x in jax.tree_util.tree_leaves(scan_info)))

    def test_legacy_config_defaults_to_chunking(self):
        new = self.create_agent()
        legacy_config = make_config()
        del legacy_config["action_chunking"]
        old = QAMNQCAgent.create(0, jnp.ones(3), jnp.ones(2), legacy_config)
        new, new_info = new.update(make_batch())
        old, old_info = old.update(make_batch())
        self.assert_tree_close(new.network.params, old.network.params)
        self.assert_tree_close(new_info, old_info)

    def test_one_step_modes_match(self):
        chunked = self.create_agent(horizon=1, chunking=True)
        unchunked = self.create_agent(horizon=1, chunking=False)
        left, li = chunked.update(make_batch(1))
        right, ri = unchunked.update(make_batch(1))
        self.assert_tree_close(left.network.params, right.network.params)
        self.assert_tree_close(li, ri)

    def test_invalid_horizons(self):
        for kwargs in (dict(horizon=0), dict(policy_horizon=6),
                       dict(chunking=False, policy_horizon=2)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                self.create_agent(**kwargs)


if __name__ == "__main__":
    unittest.main()
