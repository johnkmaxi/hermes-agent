"""Exact-label reusable-container selection, with no daemon or source-data access."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[2]
DOCKER = ROOT / 'tools/environments/docker.py'


def production_selector(namespace):
    tree = ast.parse(DOCKER.read_text())
    owner = next(node for node in tree.body if isinstance(node, ast.ClassDef)
                 and node.name == 'DockerEnvironment')
    method = next(node for node in owner.body if isinstance(node, ast.FunctionDef)
                  and node.name == '_find_reusable_container')
    method.decorator_list = []
    method.returns = None
    for arg in method.args.args + method.args.kwonlyargs:
        arg.annotation = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[method], type_ignores=[])),
                 str(DOCKER), 'exec'), namespace)
    return namespace['_find_reusable_container']


class ReuseScopeCcapTests(unittest.TestCase):
    def test_selector_requires_exact_task_profile_egress_and_environment(self):
        calls = []
        listing = SimpleNamespace(stdout='stopped\texited\nexact-running\trunning\n')
        def query(argv, **kwargs):
            calls.append((argv, kwargs))
            return listing
        namespace = {'_docker_query': query, '_EGRESS_LABEL_KEY': 'hermes-egress',
                     '_ENVIRONMENT_LABEL_KEY': 'hermes-environment'}
        selector = production_selector(namespace)
        class Fake:
            _docker_exe = 'docker'
            _labels = {'hermes-environment': 'fingerprint'}
        self.assertEqual(selector(Fake(), 'task-key', 'marketing-assistant', 'off'),
                         ('exact-running', 'running'))
        self.assertEqual(len(calls), 1)
        argv, kwargs = calls[0]
        self.assertEqual(argv[:3], ['docker', 'ps', '-a'])
        self.assertEqual(kwargs.get('timeout'), 10)
        filters = [argv[index + 1] for index, token in enumerate(argv[:-1]) if token == '--filter']
        self.assertCountEqual(filters, [
            'label=hermes-agent=1', 'label=hermes-task-id=task-key',
            'label=hermes-profile=marketing-assistant', 'label=hermes-egress=off',
            'label=hermes-environment=fingerprint'])
        self.assertNotIn('run', argv)
        self.assertNotIn('start', argv)

    def test_miss_or_failed_listing_never_claims_reusable_container(self):
        for listing in (SimpleNamespace(stdout=''), None):
            namespace = {'_docker_query': lambda *args, **kwargs: listing,
                         '_EGRESS_LABEL_KEY': 'hermes-egress',
                         '_ENVIRONMENT_LABEL_KEY': 'hermes-environment'}
            selector = production_selector(namespace)
            class Fake:
                _docker_exe = 'docker'
                _labels = {'hermes-environment': 'fingerprint'}
            self.assertIsNone(selector(Fake(), 'task-key', 'marketing-assistant', 'off'))


if __name__ == '__main__':
    unittest.main(verbosity=2)
