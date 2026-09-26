"""Check tuning launchers without starting training processes."""
import ast
import itertools
import os
from pathlib import Path
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / 'bash_scripts' / 'param_tuning'
METHODS = {'cgq', 'dqc', 'dsrl', 'fan', 'fql', 'ifql', 'nqa', 'qam', 'rebrac'}
TASKS = {
    'antmaze-giant-navigate': 1, 'antmaze-large-navigate': 1,
    'antsoccer-arena-navigate': 4, 'cube-double-play': 2,
    'cube-triple-play': 1, 'cube-quadruple-play': 1,
    'humanoidmaze-giant-navigate': 1, 'humanoidmaze-large-navigate': 1,
    'humanoidmaze-medium-navigate': 1, 'puzzle-4x4-play': 4,
    'puzzle-4x5-play': 1, 'puzzle-4x6-play': 1, 'scene-play': 2,
}

def expected_grid(method, navigation):
    grids = {
        'ifql': (('kappa', 'best_of_n'), ((0.5, 0.7, 0.9, 0.95), (16, 32, 64))),
        'dsrl': (('noise_scale',), ((0.1, 0.2, 0.4, 0.6, 0.8, 1, 1.2, 1.4),)),
        'qam': (('inv_temp',), (tuple(1 / x for x in (0.1, 0.3, 1, 3, 10, 30)),)),
        'dqc': (('kappa_d', 'kappa_b'), ((0.5, 0.7, 0.9, 0.95),) * 2),
        'fql': (('alpha',), ((0.3, 1, 3, 10, 30, 100, 300, 1000),)),
        'fan': (('alpha1', 'alpha2'), ((10, 30, 100, 300), (0, 0.1, 0.3, 1, 3))),
        'nqa': (('inv_temp', 'tr_bound'),
                (tuple(1 / x for x in (0.3, 1, 3, 10, 30)), (-1, 1, 3))),
        # ReBRAC remains unchanged pending implementation of critic regularization.
        'rebrac': (('alpha_actor',), ((0.003, 0.01, 0.03, 0.1),)),
        'cgq': (('alpha', 'step_alpha', 'beta', 'anchor_expectile'),
                ((30, 100), (10, 30), (0.01, 0.1, 0.5, 1), (0.5, 0.6, 0.7, 0.8, 0.95))
                if navigation else
                ((100, 300), (100, 300), (0.01, 0.1, 1), (0.5, 0.8, 0.95))),
    }
    fields, axes = grids[method]
    return fields, set(itertools.product(*axes))


def capture(path, *extra_args):
    # The shell function replaces python; no training command is executed.
    command = r"""
    python() { printf '%s\0' __RUN__ "$@"; }
    echo() { :; }
    source "$1" "${@:2}"
    """
    result = subprocess.run(
        ['bash', '-c', command, 'test', str(path), *extra_args],
        cwd=ROOT, env={**os.environ, 'OGBENCH_DIR': '/test/ogbench'},
        check=True, capture_output=True,
    )
    return [part.decode().rstrip('\0').split('\0')
            for part in result.stdout.split(b'__RUN__\0')[1:]]


class ParamTuningTest(unittest.TestCase):
    def test_method_coverage_and_syntax(self):
        self.assertEqual({p.stem for p in SCRIPTS.glob('*.sh')}, METHODS)
        for path in SCRIPTS.glob('*.sh'):
            subprocess.run(['bash', '-n', str(path)], check=True)

    def test_generated_commands(self):
        expected_envs = {f'{name}-singletask-task{task}-v0' for name, task in TASKS.items()}
        total = 0
        for method in sorted(METHODS):
            with self.subTest(method=method):
                tree = ast.parse((ROOT / 'agents' / f'{method}.py').read_text())
                config = next(node for node in tree.body
                              if isinstance(node, ast.FunctionDef) and node.name == 'get_config')
                supported = {kw.arg for node in ast.walk(config)
                             if isinstance(node, ast.Call) for kw in node.keywords}
                runs = capture(SCRIPTS / f'{method}.sh', '--offline_steps=123')
                self.assertEqual(len(runs), sum(len(expected_grid(
                    method, env.startswith(('antmaze-', 'antsoccer-', 'humanoidmaze-')))[1])
                    for env in expected_envs))
                total += len(runs)
                environments = set()
                unique = set()
                actual_grids = {env: set() for env in expected_envs}
                for args in runs:
                    self.assertEqual(args[0], 'main.py')
                    self.assertEqual(args[-1], '--offline_steps=123')
                    self.assertNotIn(tuple(args), unique)
                    unique.add(tuple(args))
                    flags = dict(arg[2:].split('=', 1) for arg in args[1:])
                    self.assertEqual(flags['agent'], f'agents/{method}.py')
                    self.assertEqual(flags['run_group'], f'tune_{method}')
                    self.assertEqual(flags['horizon_length'], '5')
                    self.assertEqual(flags['seed'], '0')
                    for key in flags:
                        if key.startswith('agent.'):
                            self.assertIn(key[6:], supported, key)
                    env = flags['env_name']
                    environments.add(env)
                    navigation = env.startswith(('antmaze-', 'antsoccer-', 'humanoidmaze-'))
                    fields, _ = expected_grid(method, navigation)
                    actual_grids[env].add(tuple(float(flags['agent.' + field]) for field in fields))
                    family = env.split('-singletask-')[0]
                    large = family in ('cube-quadruple-play', 'puzzle-4x6-play',
                                       'humanoidmaze-giant-navigate')
                    if large:
                        self.assertEqual(flags['ogbench_dataset_dir'],
                                         f'/test/ogbench/data/{family}-100m-v0')
                    else:
                        self.assertNotIn('ogbench_dataset_dir', flags)
                    self.assertEqual(flags['agent.discount'],
                                     '0.999' if large or env.startswith('humanoidmaze-') else '0.995')
                    if method in ('cgq', 'dqc', 'nqa'):
                        navigation = env.startswith(('antmaze-', 'antsoccer-', 'humanoidmaze-'))
                        self.assertEqual(flags['agent.policy_execution_horizon'],
                                         '1' if navigation else '3')
                    if method != 'ifql':
                        self.assertNotIn('agent.best_of_n', flags)
                    if method in ('ifql', 'dsrl', 'qam', 'fql'):
                        self.assertEqual(flags['agent.flow_steps'], '10')
                    if method in ('fan', 'nqa'):
                        self.assertEqual(flags['agent.expectile'], '0.9')
                self.assertEqual(environments, expected_envs)
                for env, actual in actual_grids.items():
                    navigation = env.startswith(('antmaze-', 'antsoccer-', 'humanoidmaze-'))
                    self.assertEqual(actual, expected_grid(method, navigation)[1], env)
        self.assertEqual(total, 1889)


if __name__ == '__main__':
    unittest.main()
