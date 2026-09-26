"""Keep agent modules consistent with the baseline source layout."""
import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
AGENTS = sorted(path for path in (ROOT / 'agents').rglob('*.py')
                if path.name != '__init__.py')


class AgentFormatTest(unittest.TestCase):
    def test_shared_documentation_structure(self):
        topics = ('Critic learning:', 'Policy learning:', 'Horizons:',
                  'Action sampling:', 'Implementation:')
        documented_methods = {'critic_loss', 'value_loss', 'actor_loss', 'total_loss',
                              'sample_actions', 'update', 'batch_update', 'create'}
        for path in AGENTS:
            with self.subTest(path=path.relative_to(ROOT)):
                source = path.read_text()
                tree = ast.parse(source)
                overview = ast.get_docstring(tree)
                self.assertIsNotNone(overview)
                self.assertEqual(tree.body[0].lineno, 1)
                positions = []
                for topic in topics:
                    self.assertEqual(overview.count(topic), 1)
                    positions.append(overview.index(topic))
                self.assertEqual(positions, sorted(positions))
                self.assertIn('# Configuration.\n', source)
                for node in tree.body:
                    if isinstance(node, ast.ClassDef):
                        for method in node.body:
                            if isinstance(method, ast.FunctionDef) and method.name in documented_methods:
                                self.assertIsNotNone(ast.get_docstring(method), method.name)

    def test_single_explicit_config_at_end(self):
        for path in AGENTS:
            with self.subTest(path=path.relative_to(ROOT)):
                tree = ast.parse(path.read_text())
                configs = [node for node in ast.walk(tree)
                           if isinstance(node, ast.FunctionDef) and node.name == 'get_config']
                self.assertEqual(len(configs), 1)
                config = configs[0]
                self.assertIs(tree.body[-1], config)
                self.assertIsInstance(config.body[0], ast.Assign)
                constructor = config.body[0].value
                self.assertEqual(ast.unparse(constructor.func), 'ml_collections.ConfigDict')
                self.assertEqual(ast.unparse(constructor.args[0].func), 'dict')
                self.assertIsInstance(config.body[-1], ast.Return)
                self.assertEqual(ast.unparse(config.body[-1].value), 'config')

    def test_grouped_unique_imports(self):
        for path in AGENTS:
            with self.subTest(path=path.relative_to(ROOT)):
                tree = ast.parse(path.read_text())
                groups, seen = [], set()
                encountered_code = False
                for index, node in enumerate(tree.body):
                    if index == 0 and isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                        continue  # Optional module docstring.
                    if not isinstance(node, (ast.Import, ast.ImportFrom)):
                        encountered_code = True
                        continue
                    self.assertFalse(encountered_code)
                    module = node.module if isinstance(node, ast.ImportFrom) else node.names[0].name
                    root = module.split('.')[0]
                    groups.append(0 if root in ('copy', 'functools', 'typing')
                                  else 2 if root in ('agents', 'utils') else 1)
                    for alias in node.names:
                        key = (type(node).__name__, getattr(node, 'module', None), alias.name, alias.asname)
                        self.assertNotIn(key, seen)
                        seen.add(key)
                self.assertEqual(groups, sorted(groups))

    def test_spacing(self):
        for path in AGENTS:
            with self.subTest(path=path.relative_to(ROOT)):
                source = path.read_text()
                self.assertTrue(source.endswith('\n'))
                self.assertNotIn('\n\n\n\n', source)
                for line in source.splitlines():
                    self.assertEqual(line, line.rstrip())
                    self.assertNotIn('\t', line[:len(line) - len(line.lstrip())])
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node, ast.FunctionDef):
                        self.assertGreater(node.body[0].lineno, node.lineno)


if __name__ == '__main__':
    unittest.main()
