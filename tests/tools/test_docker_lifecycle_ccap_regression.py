"""Focused offline regressions for Docker environment lifecycle and file operations.

Extracted production methods run with fake transport. These tests do not start Docker
and do not substitute for full-module, mounted-runtime or CCAP workflow checks.
"""
import ast
import contextlib
import functools
from pathlib import Path
import sys
import threading
import time
import types
import unittest

ROOT = Path(__file__).resolve().parents[2]
D = 'tools/environments/docker.py'
F = 'tools/file_operations.py'
L = 'tools/terminal_tool_lifecycle.py'


def extract(path, name, ns, owner=None):
    tree = ast.parse((ROOT / path).read_text())
    nodes = tree.body if owner is None else next(
        node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == owner
    ).body
    node = next(node for node in nodes if isinstance(node, ast.FunctionDef) and node.name == name)
    node.decorator_list = []
    node.returns = None
    for arg in node.args.args + node.args.kwonlyargs:
        arg.annotation = None
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[])), path, 'exec'), ns)
    return ns[name]


class Unavailable(Exception):
    pass


class WriteResult:
    def __init__(self, error=None):
        self.error = error


class TimedOut:
    exit_code = 124
    stdout = 'timeout: outcome unknown'


class FakeDockerBase:
    def execute(self, command, cwd='', **kwargs):
        self.commands.append(command)
        return self.result


class DockerLifecycleCcapTests(unittest.TestCase):
    def setUp(self):
        ns = {'FakeDockerBase': FakeDockerBase, 'functools': functools, 'threading': threading,
              'EnvironmentConnectionError': Unavailable, '_EGRESS_LABEL_KEY': 'hermes-egress',
              'bash_argv': lambda cmd, login: ['bash', '-c', cmd],
              'prepend_unset': lambda cmd, names: cmd,
              '_popen_bash': lambda cmd, data, **kw: cmd,
              'strip_sandbox_privileges': lambda *args: None}
        owner = next(node for node in ast.parse((ROOT / D).read_text()).body
                     if isinstance(node, ast.ClassDef) and node.name == 'DockerEnvironment')
        names = {'_run_bash', 'cleanup', 'stop_idle', 'execute', '_is_container_gone'}
        methods = [node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name in names]
        if {node.name for node in methods} != names:
            raise AssertionError('production Docker method dependency missing')
        constants = [node for node in owner.body if isinstance(node, ast.Assign)
                     and any(isinstance(target, ast.Name) and target.id == '_NO_CONTAINER_PATTERNS'
                             for target in node.targets)]
        if len(constants) != 1:
            raise AssertionError('production container-gone patterns missing or ambiguous')
        for method in methods:
            method.returns = None
            for arg in method.args.args + method.args.kwonlyargs:
                arg.annotation = None
        if '_hold_docker_operation' in (ROOT / D).read_text():
            extract(D, '_hold_docker_operation', ns)
        cls = ast.ClassDef(name='DockerEnvironment', bases=[ast.Name(id='FakeDockerBase', ctx=ast.Load())],
                           keywords=[], body=constants + methods, decorator_list=[])
        exec(compile(ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[])), D, 'exec'), ns)
        self.Docker = ns['DockerEnvironment']
        self.lookups = []

    def env(self):
        backend = self.Docker()
        backend._operation_lock = threading.RLock()
        backend._allow_stale_reattach = True
        backend._container_id = 'exact'
        backend._snapshot_container_id = 'exact'
        backend._snapshot_ready = True
        backend._labels = {'hermes-task-id': 'default', 'hermes-profile': 'marketing-assistant',
                           'hermes-environment': 'fingerprint'}
        backend._docker_exe = 'docker'
        backend._profile_scoped_passthrough = False
        backend._persist_across_processes = True
        backend._persistent = True
        backend._sandbox_mounts = []
        backend._home_dir = backend._workspace_dir = None
        backend._init_env_args = []
        backend._start_teardown = lambda work, log: None
        backend._docker_client_env = lambda values: None
        backend.match = ('exact', 'running')
        backend._find_reusable_container = lambda *labels: (self.lookups.append(labels) or backend.match)
        backend._recreate_container = lambda: (_ for _ in ()).throw(AssertionError('duplicate create forbidden'))
        backend.commands = []
        backend.result = {'returncode': 125, 'output': 'No such container'}
        return backend

    def file_write(self):
        ns = {'functools': functools, 'nullcontext': contextlib.nullcontext,
              'os': __import__('os'), 'time': time, 'WriteResult': WriteResult,
              'LINTERS_INPROC': {}, 'get_write_denied_error': lambda path: None}
        return extract(F, '_hold_file_operation', ns)(extract(F, 'write_file', ns, 'ShellFileOperations'))

    def test_exact_running_reattach_and_intentional_close(self):
        backend = self.env()
        backend.cleanup()
        self.assertIsNone(backend._container_id)
        self.assertEqual(backend._run_bash('true')[:3], ['docker', 'exec', 'exact'])
        self.assertEqual(len(self.lookups), 1)
        backend = self.env()
        backend.cleanup()
        backend.match = None
        with self.assertRaises(Unavailable):
            backend._run_bash('write-once')
        backend = self.env()
        backend.stop_idle()
        with self.assertRaises(Unavailable):
            backend._run_bash('true')
        backend = self.env()
        backend.cleanup()
        backend.match = ('exact', 'exited')
        with self.assertRaises(Unavailable):
            backend._run_bash('true')

    def test_uncertain_command_not_replayed(self):
        backend = self.env()
        self.assertEqual(backend.execute('atomic-write-once'), backend.result)
        self.assertEqual(backend.commands, ['atomic-write-once'])

    def test_real_file_entrypoints_and_active_write(self):
        owner = next(node for node in ast.parse((ROOT / F).read_text()).body
                     if isinstance(node, ast.ClassDef) and node.name == 'ShellFileOperations')
        for name in ('read_file', 'read_file_raw', 'read_file_bytes', 'write_file',
                     'patch_replace', 'patch_v4a', 'delete_file', 'move_file', 'search'):
            method = next(node for node in owner.body if isinstance(node, ast.FunctionDef) and node.name == name)
            self.assertIn('_hold_file_operation',
                          [node.id for node in method.decorator_list if isinstance(node, ast.Name)], name)
        backend = self.env()
        entered, release = threading.Event(), threading.Event()
        calls, done = [], []
        class Ops:
            def __init__(self):
                self.env = backend
            _expand_path = lambda self, path: path
            _reject_unencodable = lambda self, path, content: None
            _fail_closed_syntax_error = lambda self, path, ext, content: None
            _lsp_handles_extension = lambda self, ext: False
            def _probe_write_target(self, path, pre, want):
                entered.set()
                release.wait(3)
                calls.append('probe')
                return False, pre, None
            def _atomic_write(self, path, content):
                calls.append('atomic')
                return TimedOut()
            def _verify_written_hash(self, *args):
                raise AssertionError('uncertain write cannot be verified or replayed')
        write = self.file_write()
        writer = threading.Thread(target=lambda: done.append(write(Ops(), 'case-a.txt', 'test bytes').error))
        janitor = threading.Thread(target=lambda: (entered.wait(2), backend.cleanup(), done.append('cleanup')))
        writer.start()
        janitor.start()
        self.assertTrue(entered.wait(2))
        self.assertIsNotNone(backend._container_id)
        release.set()
        writer.join(3)
        janitor.join(3)
        self.assertFalse(writer.is_alive() or janitor.is_alive())
        self.assertEqual(calls, ['probe', 'atomic'])
        self.assertCountEqual(done, ['cleanup', 'Failed to write file: timeout: outcome unknown'])

    def test_three_parallel_mutations_each_once(self):
        backend = self.env()
        seen, results = [], []
        gate = threading.Barrier(4)
        class Ops:
            def __init__(self):
                self.env = backend
            _expand_path = lambda self, path: path
            _reject_unencodable = lambda self, path, content: None
            _fail_closed_syntax_error = lambda self, path, ext, content: None
            _lsp_handles_extension = lambda self, ext: False
            def _probe_write_target(self, path, pre, want):
                return False, pre, None
            def _atomic_write(self, path, content):
                seen.append(path)
                return TimedOut()
            def _verify_written_hash(self, *args):
                raise AssertionError('uncertain write must not verify')
        write = self.file_write()
        def run(index):
            gate.wait(3)
            results.append(write(Ops(), f'case-{index}.txt', 'test bytes').error)
        workers = [threading.Thread(target=run, args=(index,)) for index in range(3)]
        for worker in workers:
            worker.start()
        gate.wait(3)
        for worker in workers:
            worker.join(3)
        self.assertFalse(any(worker.is_alive() for worker in workers))
        self.assertCountEqual(seen, ['case-0.txt', 'case-1.txt', 'case-2.txt'])
        self.assertEqual(len(results), 3)
        self.assertTrue(all('timeout' in result for result in results))

    def test_real_reaper_keeps_inflight_env(self):
        if 'lease.acquire(blocking=False)' not in (ROOT / L).read_text():
            self.fail('baseline reaper does not lease active work')
        backend = self.env()
        backend._operation_lock.acquire()
        active, activity = {'default': backend}, {'default': 0.0}
        module = types.ModuleType('tools.terminal_tool')
        module._active_environments = active
        module._last_activity = activity
        module._env_lock = threading.Lock()
        module._creation_locks = {}
        module._creation_locks_lock = threading.Lock()
        previous = sys.modules.get('tools.terminal_tool')
        sys.modules['tools.terminal_tool'] = module
        registry = types.ModuleType('tools.process_registry')
        registry.process_registry = types.SimpleNamespace(has_active_processes=lambda key: False)
        previous_registry = sys.modules.get('tools.process_registry')
        sys.modules['tools.process_registry'] = registry
        ns = {'time': time, 'threading': threading, '_is_workspace_key': lambda key: False,
              '_clear_file_ops_cache': lambda key: None,
              '_teardown_env': lambda *args, **kwargs: None}
        reaper = extract(L, '_cleanup_inactive_envs', ns)
        try:
            worker = threading.Thread(target=lambda: reaper(1))
            worker.start()
            worker.join(2)
            self.assertFalse(worker.is_alive())
            self.assertIs(active.get('default'), backend)
        finally:
            backend._operation_lock.release()
            if previous is None:
                sys.modules.pop('tools.terminal_tool', None)
            else:
                sys.modules['tools.terminal_tool'] = previous
            if previous_registry is None:
                sys.modules.pop('tools.process_registry', None)
            else:
                sys.modules['tools.process_registry'] = previous_registry


if __name__ == '__main__':
    unittest.main(verbosity=2)
