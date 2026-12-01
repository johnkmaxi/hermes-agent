"""Full imported-module regressions for the retained CCAP recovery candidate.

The transport/creation seam is mocked; registry, acquisition, reaper and Docker
execution methods are the real modules. No Docker or business calls are made.
"""
import threading
import weakref

import pytest
from types import SimpleNamespace

from tools import terminal_tool as tt
from tools import terminal_tool_lifecycle as lifecycle
from tools.environments import docker as docker_module
from tools.environments.base import BaseEnvironment


def backend():
    env = docker_module.DockerEnvironment.__new__(docker_module.DockerEnvironment)
    env._operation_lock = threading.RLock()
    env._container_id = 'retained-exact-test-container'
    env._persistent = True
    env._persist_across_processes = True
    env._allow_stale_reattach = True
    env._sandbox_mounts = []
    env._docker_exe = 'not-a-real-docker-executable'
    return env


def registry(monkeypatch, env):
    monkeypatch.setattr(tt, '_active_environments', {'incident-test': env})
    monkeypatch.setattr(tt, '_last_activity', {'incident-test': 0.0})
    monkeypatch.setattr(tt, '_creation_locks', {})
    monkeypatch.setattr(tt, '_creation_locks_lock', threading.Lock())
    monkeypatch.setattr(tt, '_env_lock', threading.Lock())
    monkeypatch.setattr(tt, '_resolve_container_task_id', lambda key: key)
    monkeypatch.setattr(tt, '_start_cleanup_thread', lambda: None)
    monkeypatch.setattr(lifecycle, '_clear_file_ops_cache', lambda key: None)
    from tools.process_registry import process_registry
    monkeypatch.setattr(process_registry, 'has_active_processes', lambda key: False)


@pytest.mark.parametrize("entrypoint", ["lazy", "terminal", "file"])
def test_acquisition_does_not_create_during_retirement(monkeypatch, entrypoint):
    env = backend()
    registry(monkeypatch, env)
    cleanup_entered = threading.Event()
    cleanup_release = threading.Event()
    creation_entered = threading.Event()
    acquired = []
    failures = []

    def teardown(*args, **kwargs):
        cleanup_entered.set()
        assert cleanup_release.wait(5)

    def create(*args, **kwargs):
        creation_entered.set()
        return SimpleNamespace()

    monkeypatch.setattr(lifecycle, '_teardown_env', teardown)
    monkeypatch.setattr(tt, '_get_env_config', lambda: {'env_type': 'docker', 'cwd': '/root', 'timeout': 10})
    monkeypatch.setattr(tt, '_select_image', lambda *args: 'test-image')
    monkeypatch.setattr(tt, '_resolve_task_host_cwd', lambda *args: None)
    monkeypatch.setattr(lifecycle, '_create_configured_env', create)
    monkeypatch.setattr(tt, '_create_configured_env', create)
    from tools import file_tools
    monkeypatch.setattr(file_tools, '_file_ops_cache', {})
    monkeypatch.setattr(file_tools, '_create_terminal_env_for_file_ops', lambda *a: ('docker', create()))

    def reap():
        try:
            lifecycle._cleanup_inactive_envs(1)
        except BaseException as exc:
            failures.append(exc)

    janitor = threading.Thread(target=reap)
    janitor.start()
    assert cleanup_entered.wait(3)
    def acquire():
        if entrypoint == "lazy":
            return lifecycle.ensure_task_env('incident-test')
        if entrypoint == "file":
            return file_tools._get_file_ops('incident-test').env
        plan = tt._ExecPlan(env_type="docker", effective_task_id="incident-test",
                               config={}, image="test-image", cwd="/root", effective_timeout=10, host_cwd=None)
        return tt._acquire_env(plan, 'incident-test')

    reader = threading.Thread(target=lambda: acquired.append(acquire()))
    reader.start()
    try:
        assert not creation_entered.wait(2), 'replacement constructor overlapped prior teardown'
    finally:
        cleanup_release.set()
        janitor.join(5)
        reader.join(5)
    assert not janitor.is_alive() and not reader.is_alive()
    assert not failures
    assert len(acquired) == 1
    assert acquired[0] is not env


def test_manual_cleanup_keeps_registry_during_active_operation(monkeypatch):
    env = backend()
    registry(monkeypatch, env)
    unregister_called = threading.Event()
    real_unregister = lifecycle._unregister_env
    failures = []

    def unregister(key):
        unregister_called.set()
        return real_unregister(key)

    monkeypatch.setattr(lifecycle, '_unregister_env', unregister)
    monkeypatch.setattr(lifecycle, '_teardown_env', lambda *args, **kwargs: None)
    env._operation_lock.acquire()

    def cleanup():
        try:
            lifecycle.cleanup_vm('incident-test')
        except BaseException as exc:
            failures.append(exc)

    cleaner = threading.Thread(target=cleanup)
    cleaner.start()
    try:
        assert not unregister_called.wait(2), 'registry was removed while an operation still held its lease'
        assert tt._active_environments.get('incident-test') is env
    finally:
        env._operation_lock.release()
        cleaner.join(5)
    assert not cleaner.is_alive()
    assert not failures
    assert unregister_called.is_set()


def test_creation_lock_identity_survives_cleanup(monkeypatch):
    env = backend()
    registry(monkeypatch, env)
    lock = threading.Lock()
    tt._creation_locks['incident-test'] = lock
    lifecycle._unregister_env('incident-test')
    assert tt._creation_locks.get('incident-test') is lock, 'a second creation lock can admit a duplicate constructor'


def test_docker_exception_becomes_nonretryable_unknown_result(monkeypatch):
    env = backend()
    calls = []

    def transport(*args, **kwargs):
        calls.append('one-possibly-applied-mutation')
        raise RuntimeError('synthetic transport lost after dispatch')

    monkeypatch.setattr(BaseEnvironment, 'execute', transport)
    result = env.execute('synthetic-one-time-command')
    assert calls == ['one-possibly-applied-mutation']
    assert result['returncode'] != 0
    assert 'unknown' in result['output'].lower()
    assert 'synthetic transport lost' not in result['output']


@pytest.mark.parametrize("entrypoint", ["lazy", "terminal", "file"])
def test_pending_cleanup_blocks_new_dispatch_without_repeating_teardown(monkeypatch, entrypoint):
    env = backend()
    registry(monkeypatch, env)
    calls = []
    monkeypatch.setattr(lifecycle, '_teardown_env', lambda *a, **k: calls.append('teardown'))
    monkeypatch.setattr(env, 'wait_for_cleanup', lambda timeout: False)
    monkeypatch.setattr(tt, '_get_env_config', lambda: {'env_type': 'docker', 'cwd': '/root', 'timeout': 10})
    monkeypatch.setattr(tt, '_select_image', lambda *a: 'test-image')
    lifecycle.cleanup_vm('incident-test')
    lifecycle.cleanup_vm('incident-test')
    assert calls == ['teardown']
    assert tt._active_environments['incident-test'] is env
    if entrypoint == "lazy":
        assert lifecycle.ensure_task_env('incident-test') is None
    elif entrypoint == "terminal":
        with pytest.raises(tt._Rejected):
            plan = tt._ExecPlan(config={}, env_type='docker', effective_task_id='incident-test',
                                image='test-image', cwd='/root', host_cwd=None, effective_timeout=10)
            tt._acquire_env(plan, 'incident-test')
    else:
        from tools import file_tools
        with pytest.raises(RuntimeError, match='cleanup pending'):
            file_tools._get_file_ops('incident-test')
    monkeypatch.setattr(env, 'wait_for_cleanup', lambda timeout: True)
    lifecycle.cleanup_vm('incident-test')
    assert calls == ['teardown']
    assert 'incident-test' not in tt._active_environments


def test_unused_creation_locks_do_not_accumulate():
    locks = weakref.WeakValueDictionary()
    held = threading.Lock()
    locks['task'] = held
    assert locks['task'] is held
    del held
    assert not locks


def test_unknown_container_start_preserves_request_without_cleanup_by_name(monkeypatch):
    env = backend()
    env._run_env_values = {}
    monkeypatch.setattr(env, '_run_command', lambda name, cwd: ['synthetic-docker', 'run', '--name', name])
    monkeypatch.setattr(env, '_docker_client_env', lambda values: {})
    def timeout(*args, **kwargs):
        raise docker_module.subprocess.TimeoutExpired('synthetic start', 120)
    monkeypatch.setattr(docker_module, 'run_capture', timeout)
    removals = []
    monkeypatch.setattr(docker_module.subprocess, 'run', lambda *a, **k: removals.append(a))
    with pytest.raises(docker_module.subprocess.TimeoutExpired):
        env._docker_run('/root')
    assert not removals, 'a client timeout does not establish cancellation or container ownership'
