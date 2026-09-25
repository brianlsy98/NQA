"""CPU regressions: JAX_PLATFORMS=cpu python -m unittest discover -s tests."""
import importlib
from pathlib import Path
import shlex
import subprocess
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from agents import agents
from agents.fql import FQLAgent, get_config as fql_config
from agents.observation2.nfql import NFQLAgent, get_config as nfql_config


ROOT = Path(__file__).resolve().parents[1]
VARIANTS = {
    "fql_td1": (1, False, False),
    "fql_td5": (5, False, False),
    "fql_qc5": (5, True, False),
    "nfql_td1": (1, False, True),
    "nfql_td5": (5, False, True),
    "nfql_qc5": (5, True, True),
}


def make_config(name):
    horizon, chunking, distributional = VARIANTS[name]
    config = nfql_config() if distributional else fql_config()
    config.horizon_length = horizon
    config.action_chunking = chunking
    config.discount = .995
    config.actor_hidden_dims = (8, 8)
    config.value_hidden_dims = (8, 8)
    config.flow_steps = 2
    config.alpha = 3.
    return config


def make_batch(horizon):
    return {
        "observations": jnp.ones((2, 3)),
        "actions": jnp.linspace(-.8, .8, 2 * horizon * 2).reshape(2, horizon, 2),
        "next_observations": jnp.arange(2 * horizon * 3).reshape(2, horizon, 3) / 10.,
        # Same convention as Dataset.sample_sequence: cumulative discounted rewards.
        "rewards": jnp.broadcast_to(jnp.arange(1, horizon + 1), (2, horizon)),
        "masks": jnp.ones((2, horizon)),
        "valid": jnp.ones((2, horizon)),
    }


class Observation2Test(unittest.TestCase):
    def make_agent(self, name):
        config = make_config(name)
        return agents[config.agent_name].create(0, jnp.ones(3), jnp.ones(2), config)

    def assert_tree_close(self, left, right):
        self.assertEqual(jax.tree_util.tree_structure(left), jax.tree_util.tree_structure(right))
        for a, b in zip(jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)

    def test_registration_entrypoints_and_observation1_move(self):
        self.assertIs(agents["fql"], FQLAgent)
        self.assertIs(agents["nfql"], NFQLAgent)
        self.assertEqual(nfql_config().horizon_length, 5)
        self.assertTrue(nfql_config().action_chunking)
        self.assertEqual(nfql_config().expectile, .9)
        self.assertEqual(nfql_config().agent_name, "nfql")
        for name in VARIANTS:
            self.assertNotIn(name, agents)
            self.assertFalse((ROOT / "agents/observation2" / (name + ".py")).exists())
        for name in ("qam_sde_endpoint", "qam_sde_qgf", "qam_ode_endpoint", "qam_ode_qgf"):
            config = importlib.import_module("agents.observation1." + name).get_config()
            self.assertEqual(config.agent_name, name)
            self.assertTrue(agents[name].__module__.startswith("agents.observation1."))
            self.assertFalse((ROOT / "agents/ablation" / (name + ".py")).exists())

    def test_nfql_invalid_config(self):
        for name in ("nfql_td1", "nfql_td5", "nfql_qc5"):
            for key, value in (("horizon_length", 0),
                               ("horizon_length", -1),
                               ("actor_type", "best-of-n"),
                               ("expectile", 0.),
                               ("expectile", 1.)):
                with self.subTest(name=name, key=key):
                    config = make_config(name)
                    config[key] = value
                    with self.assertRaises(ValueError):
                        NFQLAgent.create(0, jnp.ones(3), jnp.ones(2), config)

    def test_scalar_fql_backups_use_requested_horizon(self):
        for name in ("fql_td1", "fql_td5", "fql_qc5"):
            with self.subTest(name=name):
                agent = self.make_agent(name)
                horizon, chunking, _ = VARIANTS[name]
                batch = make_batch(horizon)
                rng = jax.random.PRNGKey(7)
                _, sample_rng = jax.random.split(rng)
                next_obs = batch["next_observations"][:, -1]
                next_actions = agent.sample_actions(next_obs, rng=sample_rng)
                next_q = agent.network.select("target_critic")(next_obs, next_actions).mean(0)
                target = batch["rewards"][:, -1] + .995 ** horizon * next_q
                actions = (batch["actions"].reshape(2, -1) if chunking
                           else batch["actions"][:, 0])
                q = agent.network.select("critic")(batch["observations"], actions)
                loss, _ = agent.critic_loss(batch, agent.network.params, rng)
                np.testing.assert_allclose(loss, jnp.square(q - target).mean(), rtol=1e-5)

    def test_updates_sampling_and_scans_all_six(self):
        for name, (horizon, chunking, _) in VARIANTS.items():
            with self.subTest(name=name):
                agent = self.make_agent(name)
                batch = make_batch(horizon)
                updated, info = agent.update(batch)
                self.assertTrue(all(np.isfinite(v).all()
                                    for v in jax.tree_util.tree_leaves((updated.network.params, info))))
                self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(
                    jax.tree_util.tree_leaves(agent.network.params),
                    jax.tree_util.tree_leaves(updated.network.params))))
                expected_dim = 2 * (horizon if chunking else 1)
                for obs in (jnp.ones(3), jnp.ones((2, 3))):
                    actions = updated.sample_actions(obs, rng=jax.random.PRNGKey(10))
                    self.assertEqual(actions.shape, obs.shape[:-1] + (expected_dim,))
                    self.assertTrue(np.all(np.abs(actions) <= 1))
                _, scan_info = updated.batch_update(
                    jax.tree_util.tree_map(lambda x: x[None], batch))
                self.assertTrue(all(np.isfinite(v).all()
                                    for v in jax.tree_util.tree_leaves(scan_info)))
                # Match existing FQL: Polyak uses the pre-gradient online critic.
                expected_target = jax.tree_util.tree_map(
                    lambda p, old: agent.config["tau"] * p + (1 - agent.config["tau"]) * old,
                    agent.network.params["modules_critic"],
                    agent.network.params["modules_target_critic"],
                )
                self.assert_tree_close(expected_target, updated.network.params["modules_target_critic"])

    def test_nfql_bellman_noise_coupling_horizon_and_expectile(self):
        rng = jax.random.PRNGKey(19)
        for name in ("nfql_td1", "nfql_td5", "nfql_qc5"):
            with self.subTest(name=name):
                agent = self.make_agent(name)
                horizon = VARIANTS[name][0]
                batch = make_batch(horizon)
                batch["masks"] = batch["masks"].at[0, -1].set(0)
                # Exercise both a terminal target and a live bootstrap target.
                actions = agent._actions(batch["actions"], agent.config)
                remaining_rng, noise_rng = jax.random.split(rng)
                noise = jax.random.normal(noise_rng, actions.shape)
                next_obs = batch["next_observations"][:, -1]
                next_actions = jnp.clip(
                    agent.network.select("actor_onestep_flow")(next_obs, noise), -1, 1)
                next_z = agent.network.select("critic_z")(next_obs, next_actions).mean(0)
                target = (batch["rewards"][:, -1] + .995 ** horizon
                          * batch["masks"][:, -1] * next_z)
                q = agent.network.select("critic")(
                    batch["observations"], jnp.concatenate((actions, noise), -1))
                expected_q = (jnp.square(q - target) * batch["valid"][:, -1]).mean()
                _, z_rng = jax.random.split(remaining_rng)
                z_noise = jax.random.normal(z_rng, actions.shape)
                target_z = agent.network.select("target_critic")(
                    batch["observations"], jnp.concatenate((actions, z_noise), -1)).mean(0)
                z = agent.network.select("critic_z")(batch["observations"], actions)
                diff = target_z - z
                expected_z = (jnp.where(diff >= 0, .9, .1) * diff ** 2
                              * batch["valid"][:, -1]).mean()
                loss, info = agent.critic_loss(batch, agent.network.params, rng)
                np.testing.assert_allclose(info["q_loss"], expected_q, rtol=1e-5)
                np.testing.assert_allclose(info["z_loss"], expected_z, rtol=1e-5)
                np.testing.assert_allclose(loss, expected_q + expected_z, rtol=1e-5)
                # An invalid row must affect neither critic, even if its reward/actions change.
                masked = dict(batch, valid=batch["valid"].at[1, -1].set(0))
                changed = dict(masked, rewards=masked["rewards"].at[1].set(999),
                               actions=masked["actions"].at[1].set(.99))
                masked_loss, _ = agent.critic_loss(masked, agent.network.params, rng)
                changed_loss, _ = agent.critic_loss(changed, agent.network.params, rng)
                np.testing.assert_allclose(masked_loss, changed_loss, rtol=1e-5)
                # Invalidate all sequences: neither Q nor Z receives a gradient.
                invalid = dict(batch, valid=jnp.zeros_like(batch["valid"]))
                value, grads = jax.value_and_grad(
                    lambda p: agent.critic_loss(invalid, p, rng)[0])(agent.network.params)
                self.assertEqual(float(value), 0.)
                for grad in jax.tree_util.tree_leaves(grads):
                    np.testing.assert_array_equal(grad, 0.)

    def test_single_action_td_ignores_later_actions_but_qc_does_not(self):
        rng = jax.random.PRNGKey(9)
        batch = make_batch(5)
        changed = dict(batch, actions=batch["actions"].at[:, 1:].set(.99))
        for name in ("fql_td5", "nfql_td5", "fql_qc5", "nfql_qc5"):
            agent = self.make_agent(name)
            loss, _ = agent.critic_loss(batch, agent.network.params, rng)
            changed_loss, _ = agent.critic_loss(changed, agent.network.params, rng)
            if name.endswith("td5"):
                np.testing.assert_allclose(loss, changed_loss)
            else:
                self.assertFalse(np.isclose(loss, changed_loss))

    def test_nfql_retains_fql_flow_and_distillation_not_fan_actor(self):
        rng = jax.random.PRNGKey(8)
        for suffix in ("td1", "td5", "qc5"):
            scalar = self.make_agent("fql_" + suffix)
            noisy = self.make_agent("nfql_" + suffix)
            batch = make_batch(scalar.config["horizon_length"])
            for key in ("modules_actor_bc_flow", "modules_actor_onestep_flow"):
                self.assert_tree_close(scalar.network.params[key], noisy.network.params[key])
            _, si = scalar.actor_loss(batch, scalar.network.params, rng)
            total, ni = noisy.actor_loss(batch, noisy.network.params, rng)
            for key in ("bc_flow_loss", "distill_loss"):
                np.testing.assert_allclose(si[key], ni[key], rtol=1e-5)
            np.testing.assert_allclose(total, ni["bc_flow_loss"]
                                       + 3 * ni["distill_loss"] + ni["q_loss"], rtol=1e-5)
            self.assertNotIn("z_loss", ni)
            grads = jax.grad(lambda p: noisy.actor_loss(batch, p, rng)[0])(noisy.network.params)
            for key in ("modules_critic", "modules_target_critic", "modules_critic_z"):
                for leaf in jax.tree_util.tree_leaves(grads[key]):
                    np.testing.assert_array_equal(leaf, 0.)

    def test_launcher_dry_run_covers_tasks_and_variants(self):
        # Replace python with a shell function: inspect commands without training.
        command = ('python() { printf "COMMAND %s\\n" "$*"; }; export -f python; '
                   'bash bash_scripts/observation/fql_vs_critic_variants.sh')
        result = subprocess.run(["bash", "-c", command], cwd=ROOT,
                                text=True, capture_output=True, check=True)
        lines = [line for line in result.stdout.splitlines() if line.startswith("COMMAND ")]
        self.assertEqual(len(lines), 18)
        seen = set()
        for line in lines:
            flags = dict(arg[2:].split("=", 1) for arg in shlex.split(line)[2:] if arg.startswith("--"))
            name = flags["tags"].split(",")[-1]
            seen.add((flags["env_name"], name))
            self.assertEqual(int(flags["horizon_length"]), VARIANTS[name][0])
            self.assertEqual(float(flags["agent.alpha"]),
                             3 if flags["env_name"].startswith("antmaze") else 300)
            self.assertTrue((ROOT / flags["agent"]).is_file())
            self.assertEqual(flags["agent"], "agents/observation2/nfql.py"
                             if VARIANTS[name][2] else "agents/fql.py")
            self.assertEqual(flags["agent.action_chunking"], str(VARIANTS[name][1]))
            self.assertEqual("agent.expectile" in flags, VARIANTS[name][2])
            self.assertNotIn("agent.inv_temp", flags)
            self.assertNotIn("agent.best_of_n", flags)
        self.assertEqual(len(seen), 18)


if __name__ == "__main__":
    unittest.main()
