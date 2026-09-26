"""CPU tests for QAMF, FAN-NQC, and expected-return QAA."""
import unittest
import subprocess
import sys

from absl import flags as absl_flags
from ml_collections import config_flags

import jax
import jax.numpy as jnp
import numpy as np

from agents import agents
from agents.ablation import qamf, fan_nqc, qaa, qaa_dqc, qam_dqc, qam_nqc
from agents.fan import FANAgent
from agents import fan, nqa, dqc, cgq, ifql, fql


def batch(horizon=5):
    return dict(
        observations=jnp.ones((2, 3)),
        actions=jnp.linspace(-0.7, 0.8, 4 * horizon).reshape(2, horizon, 2),
        next_observations=jnp.full((2, horizon, 3), 0.5),
        rewards=jnp.broadcast_to(jnp.arange(1, horizon + 1), (2, horizon)),
        masks=jnp.ones((2, horizon)), valid=jnp.ones((2, horizon)),
    )


def create(module, **overrides):
    config = module.get_config()
    config.actor_hidden_dims = (8, 8)
    config.value_hidden_dims = (8, 8)
    if 'best_of_n' in config:
        config.best_of_n = 1  # Small single-draw smoke tests; defaults checked separately.
    if 'flow_steps' in config:
        config.flow_steps = 2
    config.update(overrides)
    return agents[config.agent_name].create(0, jnp.ones(3), jnp.ones(2), config)


class PolicyAblationsTest(unittest.TestCase):
    def test_direct_policy_sampling(self):
        cases = [(fan, dict(action_chunking=False), 'actor_onestep_flow', 2),
                 (fan, dict(action_chunking=True), 'actor_onestep_flow', 10),
                 (fan_nqc, dict(policy_execution_horizon=1), 'actor_onestep_flow', 2),
                 (fan_nqc, dict(policy_execution_horizon=5), 'actor_onestep_flow', 10),
                 (nqa, dict(policy_execution_horizon=1), 'actor_one_step', 2),
                 (nqa, dict(policy_execution_horizon=3), 'actor_one_step', 6),
                 (cgq, dict(policy_execution_horizon=1), 'step_actor_onestep_flow', 2)]
        key = jax.random.PRNGKey(22)
        for module, options, actor, width in cases:
            with self.subTest(agent=module.__name__, options=options):
                self.assertNotIn('best_of_n', module.get_config())
                agent = create(module, **options)
                for obs in (jnp.ones(3), jnp.ones((2, 3)), jnp.ones((2, 2, 3))):
                    noise = jax.random.normal(key, obs.shape[:-1] + (width,))
                    expected = jnp.clip(agent.network.select(actor)(obs, noise), -1, 1)
                    self.assert_close(agent.sample_actions(obs, key), expected)
                    if module is cgq:
                        chunk_noise = jax.random.normal(key, obs.shape[:-1] + (10,))
                        expected_chunk = jnp.clip(agent.network.select('chunk_actor_onestep_flow')(
                            obs, chunk_noise), -1, 1)
                        self.assert_close(agent.sample_chunk_actions(obs, key), expected_chunk)
                updated, info = agent.update(batch())
                for leaf in jax.tree_util.tree_leaves((updated.network.params, info)):
                    self.assertTrue(np.isfinite(leaf).all())

    def test_nqa_direct_target_noise(self):
        agent = create(nqa, policy_execution_horizon=1)
        data = batch()
        key = jax.random.PRNGKey(17)
        noise = jax.random.normal(jax.random.split(key)[0], (2, 2))
        next_obs = data['next_observations'][:, -1]
        actions = jnp.clip(agent.network.select('actor_one_step')(next_obs, noise), -1, 1)
        next_z = agent.network.select('critic_z')(next_obs, actions).mean(0)
        target = data['rewards'][:, -1] + agent.config['discount'] ** 5 * next_z
        chunks = data['actions'].reshape(2, -1)
        q = agent.network.select('critic')(data['observations'], jnp.concatenate((chunks, noise), -1))
        _, info = agent.critic_loss(data, agent.network.params, key)
        self.assert_close(info['critic_loss'], jnp.square(q - target).mean())

    def test_renamed_candidate_counts(self):
        for module, options in [(ifql, {}), (fql, dict(actor_type='best-of-n'))]:
            with self.subTest(agent=module.__name__):
                config = module.get_config()
                self.assertEqual(config.best_of_n, 32)
                self.assertNotIn('num_samples', config)
                self.assertNotIn('actor_num_samples', config)
                agent = create(module, best_of_n=32, **options)
                for obs in (jnp.ones(3), jnp.ones((2, 3))):
                    actions = agent.sample_actions(obs, jax.random.PRNGKey(0))
                    self.assertEqual(actions.shape, obs.shape[:-1] + (10,))
                    self.assertTrue(np.isfinite(actions).all())

    def assert_close(self, left, right):
        for a, b in zip(jax.tree_util.tree_leaves(left), jax.tree_util.tree_leaves(right)):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)

    def test_registration(self):
        for module in (qaa_dqc, qam_dqc, qam_nqc):
            self.assertEqual(module.get_config().best_of_n, 32)
        for name, cls in [('qamf', qamf.QAMFAgent), ('fan_nqc', fan_nqc.FANNQCAgent),
                          ('qaa', qaa.QAAAgent)]:
            self.assertIs(agents[name], cls)

    def test_update_sampling_and_scan(self):
        cases = [(qamf, dict(use_nqc=nqc, action_chunking=chunk))
                 for nqc in (False, True) for chunk in (False, True)]
        cases += [(qaa, dict(action_chunking=chunk)) for chunk in (False, True)]
        cases += [(fan_nqc, {})]
        cases += [(qamf, dict(use_nqc=True, policy_execution_horizon=1)),
                  (fan_nqc, dict(policy_execution_horizon=1))]
        for module, options in cases:
            with self.subTest(agent=module.__name__, **options):
                agent = create(module, **options)
                data = batch()
                updated, info = agent.update(data)
                self.assertIsInstance(updated, type(agent))
                for leaf in jax.tree_util.tree_leaves((updated.network.params, info)):
                    self.assertTrue(np.isfinite(leaf).all())
                for name in agent.network.params:
                    if 'target_' not in name:
                        self.assertTrue(any(not np.array_equal(a, b) for a, b in zip(
                            jax.tree_util.tree_leaves(agent.network.params[name]),
                            jax.tree_util.tree_leaves(updated.network.params[name]))), name)
                for obs in (jnp.ones(3), jnp.ones((2, 3))):
                    actions = updated.sample_actions(obs, jax.random.PRNGKey(9))
                    width = 2 * options.get('policy_execution_horizon',
                                            5 if options.get('action_chunking', True) else 1)
                    self.assertEqual(actions.shape, obs.shape[:-1] + (width,))
                    self.assertTrue(np.all(np.abs(actions) <= 1))
                stacked = jax.tree_util.tree_map(lambda x: jnp.stack([x, x]), data)
                scanned, scan_info = agent.batch_update(stacked)
                for leaf in jax.tree_util.tree_leaves((scanned.network.params, scan_info)):
                    self.assertTrue(np.isfinite(leaf).all())

    def test_expected_return_targets_and_masks(self):
        key = jax.random.PRNGKey(7)
        for module in (qamf, qaa):
            for chunking in (False, True):
                with self.subTest(agent=module.__name__, chunking=chunking):
                    agent = create(module, action_chunking=chunking)
                    self.assertNotIn('modules_critic_z', agent.network.params)
                    data = batch()
                    data['masks'] = data['masks'].at[0, -1].set(0)
                    next_obs = data['next_observations'][:, -1]
                    next_actions = agent.sample_actions(next_obs, key)
                    next_q = agent.network.select('target_critic')(next_obs, next_actions).mean(0)
                    target = data['rewards'][:, -1] + agent.config['discount'] ** 5 * data['masks'][:, -1] * next_q
                    actions = data['actions'].reshape(2, -1) if chunking else data['actions'][:, 0]
                    q = agent.network.select('critic')(data['observations'], actions)
                    loss, _ = agent.critic_loss(data, agent.network.params, key)
                    np.testing.assert_allclose(loss, jnp.square(q - target).mean(), rtol=1e-5)
                    invalid = dict(data, valid=jnp.zeros_like(data['valid']))
                    loss, grads = jax.value_and_grad(lambda p: agent.critic_loss(invalid, p, key)[0])(agent.network.params)
                    self.assertEqual(float(loss), 0)
                    for leaf in jax.tree_util.tree_leaves(grads):
                        np.testing.assert_array_equal(leaf, jnp.zeros_like(leaf))

    def test_nqc_uses_deployed_policy_noise(self):
        key = jax.random.PRNGKey(7)
        agent = create(qamf, use_nqc=True)
        data = batch()
        noise = jax.random.normal(jax.random.split(key)[1], (2, 10))
        next_obs = data['next_observations'][:, -1]
        next_action = jnp.clip(agent.network.select('actor_onestep_flow')(next_obs, noise), -1, 1)
        next_z = agent.network.select('critic_z')(next_obs, next_action).mean(0)
        target = data['rewards'][:, -1] + agent.config['discount'] ** 5 * next_z
        actions = data['actions'].reshape(2, -1)
        q = agent.network.select('critic')(data['observations'], jnp.concatenate((actions, noise), -1))
        _, info = agent.critic_loss(data, agent.network.params, key)
        np.testing.assert_allclose(info['q_loss'], jnp.square(q - target).mean(), rtol=1e-5)
        invalid = dict(data, valid=jnp.zeros_like(data['valid']))
        loss, _ = agent.critic_loss(invalid, agent.network.params, key)
        self.assertEqual(float(loss), 0)

    def test_fan_preserves_both_objectives(self):
        for module in (fan, fan_nqc):
            self.assertNotIn('flow_steps', module.get_config())
            self.assertFalse(hasattr(agents[module.get_config().agent_name], 'compute_flow_actions'))
        agent = create(fan_nqc)
        original = FANAgent.create(0, jnp.ones(3), jnp.ones(2), dict(agent.config))
        key = jax.random.PRNGKey(7)
        self.assert_close(agent.total_loss(batch(), agent.network.params, key),
                          original.total_loss(batch(), original.network.params, key))

    def test_short_policy_keeps_full_nqc_chunk(self):
        for module, options in [(qamf, dict(use_nqc=True)), (fan_nqc, {})]:
            agent = create(module, policy_execution_horizon=1, **options)
            data = batch()
            key = jax.random.PRNGKey(11)
            changed = dict(data, actions=data['actions'].at[:, 1:].set(0.95))
            # Actor and Z see the first action; Q still conditions on all five.
            self.assert_close(agent.actor_loss(data, agent.network.params, key),
                              agent.actor_loss(changed, agent.network.params, key))
            original_loss, _ = agent.critic_loss(data, agent.network.params, key)
            changed_loss, _ = agent.critic_loss(changed, agent.network.params, key)
            self.assertFalse(np.isclose(original_loss, changed_loss))
            self.assertEqual(agent.network.select('critic')(
                data['observations'], jnp.ones((2, 12))).shape, (2, 2))
            self.assertEqual(agent.network.select('critic_z')(
                data['observations'], jnp.ones((2, 2))).shape, (2, 2))

    def test_humanoidmaze_launcher(self):
        # Intercept Python; no training or dataset access occurs.
        command = ('python() { printf "%s\\0" "$@"; printf "\\n"; }; export -f python; '
                   'bash bash_scripts/ablation/1step_nqc/humanoidmaze-medium.sh')
        result = subprocess.run(['bash', '-c', command], capture_output=True, text=True, check=True)
        runs = [line.split('\0')[:-1] for line in result.stdout.splitlines() if line.startswith('main.py\0')]
        self.assertEqual(len(runs), 10)
        seen = set()
        for argv in runs:
            flags = dict(arg[2:].split('=', 1) for arg in argv[1:])
            self.assertEqual(flags['run_group'], '1step_nqc')
            method = flags['tags'].split(',')[-1]
            seen.add((method, flags['seed']))
            self.assertEqual(flags['env_name'], 'humanoidmaze-medium-navigate-singletask-task1-v0')
            self.assertEqual(flags['horizon_length'], '5' if method in ('qamf_nqc', 'fan_nqc') else '1')
            self.assertNotIn('agent.best_of_n', flags)
            self.assertEqual(flags['agent.discount'], '0.999')
            self.assertEqual('agent.flow_steps' in flags, method not in ('fan', 'fan_nqc'))
            self.assertNotIn('ogbench_dataset_dir', flags)
            if method in ('qamf_nqc', 'fan_nqc'):
                self.assertEqual(flags['agent.policy_execution_horizon'], '1')
                self.assertEqual(flags['agent.action_chunking'], 'True')
            else:
                self.assertEqual(flags['agent.action_chunking'], 'False')
            if method.startswith('qamf'):
                self.assertEqual(flags['agent'], 'agents/ablation/qamf.py')
                self.assertEqual(flags['agent.use_nqc'], str(method == 'qamf_nqc'))
            if flags['seed'] == '0':
                # Parse the actual emitted agent flags, not hand-built configs.
                old_argv = sys.argv
                try:
                    sys.argv = ['test'] + [arg for arg in argv[1:] if arg.startswith('--agent')]
                    flag_values = absl_flags.FlagValues()
                    config_flags.DEFINE_config_file('agent', flag_values=flag_values)
                    flag_values(sys.argv)
                    config = flag_values.agent
                    self.assertNotIn('best_of_n', config)
                    config.horizon_length = int(flags['horizon_length'])
                    config.actor_hidden_dims = (8, 8)
                    config.value_hidden_dims = (8, 8)
                    agent = agents[config.agent_name].create(0, jnp.ones(3), jnp.ones(2), config)
                    self.assertEqual(agent.sample_actions(jnp.ones(3), jax.random.PRNGKey(0)).shape, (2,))
                finally:
                    sys.argv = old_argv
        self.assertEqual(seen, {(name, str(seed)) for name in ('qamf', 'qaa', 'fan', 'qamf_nqc', 'fan_nqc') for seed in (0, 1)})

    def test_qaa_qamf_direct_sampling_and_updates(self):
        cases = [(qamf, dict(action_chunking=False), 'actor_onestep_flow', 'critic'),
                 (qamf, dict(use_nqc=True, policy_execution_horizon=1), 'actor_onestep_flow', 'critic_z'),
                 (qaa, dict(action_chunking=False), 'actor_one_step', 'critic')]
        key = jax.random.PRNGKey(22)
        for module, config, actor, critic in cases:
            with self.subTest(agent=module.__name__, config=config):
                self.assertNotIn('best_of_n', module.get_config())
                agent = create(module, **config)
                for obs in (jnp.ones(3), jnp.ones((2, 3)), jnp.ones((2, 2, 3))):
                    noise = jax.random.normal(key, obs.shape[:-1] + (2,))
                    expected = jnp.clip(agent.network.select(actor)(obs, noise), -1, 1)
                    selected, selected_noise = agent._sample_actions_with_noise(obs, key)
                    self.assert_close(selected, expected)
                    self.assert_close(selected_noise, noise)
                    self.assert_close(agent.sample_actions(obs, key), expected)
                updated, info = agent.update(batch())
                for leaf in jax.tree_util.tree_leaves((updated.network.params, info)):
                    self.assertTrue(np.isfinite(leaf).all())

    def test_dqc_action_horizon_name(self):
        for module in (dqc, qam_dqc, qaa_dqc):
            self.assertEqual(module.get_config().policy_execution_horizon, 1)
            self.assertNotIn('policy_chunk_size', module.get_config())
            for horizon in (1, 3):
                agent = create(module, policy_execution_horizon=horizon)
                self.assertEqual(agent.config['horizon_length'], 5)
                self.assertEqual(agent.config['ac_action_dim'], 2 * horizon)
                for obs in (jnp.ones(3), jnp.ones((2, 3))):
                    action = agent.sample_actions(obs, rng=jax.random.PRNGKey(0))
                    self.assertEqual(action.shape, obs.shape[:-1] + (2 * horizon,))

    def test_qaa_dqc_best_of_32(self):
        agent = create(qaa_dqc, best_of_n=32)
        key = jax.random.PRNGKey(22)
        for obs in (jnp.ones(3), jnp.ones((2, 3))):
            noise = jax.random.normal(key, obs.shape[:-1] + (32, 2))
            tiled = jnp.broadcast_to(obs[..., None, :], noise.shape[:-1] + (3,))
            actions = jnp.clip(agent.network.select('actor_one_step')(tiled, noise), -1, 1)
            scores = agent.network.select('action_critic')(tiled, actions).mean(0)
            indices = jnp.argmax(scores, axis=-1)[..., None, None]
            expected = jnp.take_along_axis(actions, indices, -2).squeeze(-2)
            self.assert_close(agent.sample_actions(obs, key), expected)

    def test_fan_single_action_keeps_five_step_backup(self):
        agent = create(fan, action_chunking=False)
        data = batch()
        key = jax.random.PRNGKey(17)
        changed = dict(data, actions=data['actions'].at[:, 1:].set(0.99))
        self.assert_close(agent.critic_loss(data, agent.network.params, key),
                          agent.critic_loss(changed, agent.network.params, key))
        noise_key = jax.random.split(key)[1]
        next_obs = data['next_observations'][:, -1]
        noise = jax.random.normal(noise_key, (2, 2))
        actions = jnp.clip(agent.network.select('actor_onestep_flow')(next_obs, noise), -1, 1)
        next_z = agent.network.select('critic_z')(next_obs, actions).mean(0)
        _, info = agent.critic_loss(data, agent.network.params, key)
        time_key = jax.random.split(jax.random.split(key)[0])[1]
        t = jax.random.uniform(time_key, (2, 1))
        vf = agent.network.select('actor_bc_flow')(next_obs, (1-t)*noise+t*actions, t)
        penalty = jnp.square(actions-noise-vf).sum(-1)
        target = data['rewards'][:, -1] + agent.config['discount']**5 * (next_z-agent.config['alpha2']*penalty)
        q = agent.network.select('critic')(data['observations'], jnp.concatenate((data['actions'][:, 0], noise), -1))
        np.testing.assert_allclose(info['q_loss'], jnp.square(q-target).mean(), rtol=1e-5)

    def test_actor_does_not_train_critic_or_target(self):
        for module, options in [(qamf, {}), (qamf, dict(use_nqc=True)), (qaa, {})]:
            agent = create(module, **options)
            grads = jax.grad(lambda p: agent.actor_loss(batch(), p, jax.random.PRNGKey(7))[0])(agent.network.params)
            for name, params in grads.items():
                if 'critic' in name or 'target_' in name:
                    for leaf in jax.tree_util.tree_leaves(params):
                        np.testing.assert_array_equal(leaf, jnp.zeros_like(leaf))

    def test_invalid_config(self):
        for module, options in [(qamf, dict(expectile=1., use_nqc=True)),
                                (fan_nqc, dict(action_chunking=False)), (qaa, dict(flow_steps=0))]:
            with self.assertRaises(ValueError):
                create(module, **options)


if __name__ == '__main__':
    unittest.main()
