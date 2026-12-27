"""Small CPU-compatible release checks. No downloads or W&B account required."""

import csv
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import gymnasium as gym
import numpy as np
from absl.testing import flagsaver

import main
from agents import agents
from agents.nqa import get_config
from utils.flax_utils import restore_agent


class TinyEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Box(-1, 1, (2,))
        self.seeds = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.seeds.append(seed)
        return self.np_random.standard_normal(3).astype(np.float32), {}

    def step(self, action):
        return np.zeros(3, np.float32), 0., True, False, {'success': 1.}


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not main.FLAGS.is_parsed():
            main.FLAGS(['main.py'])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.run = self.root / 'nqa/test/tiny/seed_7/run'
        self.env, self.evaluation = TinyEnv(), TinyEnv()
        self.dataset = {
            'observations': np.ones((16, 3), np.float32),
            'next_observations': np.zeros((16, 3), np.float32),
            'actions': np.zeros((16, 2), np.float32),
            'terminals': np.zeros(16, np.float32),
            'masks': np.ones(16, np.float32),
            'rewards': np.zeros(16, np.float32),
        }
        self.config = get_config()
        self.config.update(dict(batch_size=4, actor_hidden_dims=(8,), value_hidden_dims=(8,), flow_steps=2))

    def train(self, **overrides):
        options = dict(agent=self.config, run_group='test', env_name='tiny', seed=7,
                       save_dir=str(self.root), offline_steps=2, online_steps=2,
                       start_training=2, horizon_length=2, save_interval=1, eval_episodes=1)
        options.update(overrides)
        data = (self.env, self.evaluation, self.dataset, None)
        with flagsaver.flagsaver(**options), patch.object(main, 'wandb') as wb, \
                patch.object(main, 'setup_wandb', return_value=wb.run), \
                patch.object(main, 'get_exp_name', return_value='run'), \
                patch.object(main, 'make_env_and_datasets', return_value=data):
            wb.run.project = 'nqa'
            wb.run.url = 'local'
            main.main(None)

    def test_registered_agents(self):
        self.assertEqual(set(agents), {'nqa', 'ifql', 'dsrl', 'qam', 'dqc', 'rebrac', 'fql', 'cgq', 'fan'})
        for name in agents:
            self.assertEqual(importlib.import_module(f'agents.{name}').get_config().agent_name, name)

    def test_train_evaluate_and_restore(self):
        self.train()
        self.assertEqual(self.env.seeds[0], 7)
        self.assertEqual(self.evaluation.seeds[0], 8)
        with (self.run / 'eval.csv').open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([row['step'] for row in rows], ['2', '4'])
        self.assertEqual([float(row['success']) for row in rows], [1., 1.])
        self.assertEqual([p.name for p in self.run.glob('params*')], ['params_4.pkl'])
        self.assertFalse((self.run / 'progress.tk').exists())
        agent = agents['nqa'].create(7, np.ones(3), np.zeros(2), self.config)
        restored = restore_agent(agent, str(self.run), 4)
        self.assertGreater(int(restored.network.step), int(agent.network.step))

    def test_shard_fraction_and_offline_final(self):
        for name in ('a.npz', 'a-val.npz', 'b.npz'):
            (self.root / name).touch()
        calls = []

        def load(name, dataset_path, dataset_only=False, **kwargs):
            calls.append(Path(dataset_path).name)
            if dataset_only:
                return self.dataset, None
            return self.env, self.evaluation, self.dataset, None

        with patch.object(main, 'make_ogbench_env_and_datasets', side_effect=load), \
                patch.object(main.ReplayBuffer, 'create_from_initial_dataset',
                             wraps=main.ReplayBuffer.create_from_initial_dataset) as replay:
            self.train(ogbench_dataset_dir=str(self.root), dataset_proportion=.5,
                       dataset_replace_interval=2, online_steps=0, save_interval=0)
        self.assertEqual(calls, ['a.npz', 'b.npz'])
        self.assertEqual(len(replay.call_args.args[0]['masks']), 8)
        self.assertTrue((self.run / 'params_2.pkl').is_file())

    def test_invalid_progress_never_restarts(self):
        self.run.mkdir(parents=True)
        progress = self.run / 'progress.tk'
        progress.write_text('online,1')
        with self.assertRaises(ValueError):
            self.train()
        progress.write_text('offline,1')
        with self.assertRaises(FileNotFoundError):
            self.train()
        progress.unlink()
        (self.run / 'params_1.pkl').touch()
        with self.assertRaisesRegex(FileNotFoundError, 'progress.tk'):
            self.train()
        self.assertFalse((self.run / 'flags.json').exists())

    def test_interrupted_run_resumes_from_offline_checkpoint(self):
        # Interrupt the first evaluation, after the step-one checkpoint.
        with patch.object(main, 'evaluate', side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):
                self.train()
        self.assertEqual((self.run / 'progress.tk').read_text(), 'offline,1')
        with patch.object(main, 'restore_agent', wraps=restore_agent) as restore:
            self.train(auto_cleanup=False, online_save_interval=1)
        self.assertEqual(restore.call_args.kwargs['restore_epoch'], 1)
        self.assertEqual(sorted(p.name for p in self.run.glob('params*')),
                         [f'params_{i}.pkl' for i in range(1, 5)])
        with (self.run / 'eval.csv').open() as f:
            self.assertEqual([row['step'] for row in csv.DictReader(f)], ['2', '4'])

    def test_invalid_dataset_selection(self):
        with self.assertRaisesRegex(ValueError, 'dataset_proportion'):
            self.train(dataset_proportion=0)
        with self.assertRaisesRegex(FileNotFoundError, 'shards'):
            self.train(ogbench_dataset_dir=str(self.root))
