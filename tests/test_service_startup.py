"""Verify startup ordering without requiring CUDA or importing the app."""
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from service import __main__ as launcher
from service.runtime_log import RUNTIME_LOG, RuntimeLogError, run_logged


def test_cuda_warmup_precedes_application_import(monkeypatch):
    events = []

    def ones(size, device):
        events.append(('allocate', size, device))
        return SimpleNamespace(item=lambda: 1.0)

    fake_torch = SimpleNamespace(
        ones=ones,
        cuda=SimpleNamespace(synchronize=lambda device: events.append(('sync', device))))
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    monkeypatch.setattr(launcher.ServiceSettings, 'from_env',
                        lambda: SimpleNamespace(device='cuda:1'))

    def import_app(name, package):
        assert events == [('allocate', 1, 'cuda:1'), ('sync', 'cuda:1')]
        events.append('import_app')
        return SimpleNamespace(main=lambda: events.append('serve'))

    monkeypatch.setattr(launcher, 'import_module', import_app)
    monkeypatch.setattr(launcher, 'report_configuration', lambda _: events.append('report'))
    launcher.run_service()
    assert events[-3:] == ['import_app', 'report', 'serve']


def test_cpu_does_not_initialize_cuda(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('CPU startup must not allocate CUDA memory')

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(ones=forbidden))
    launcher.initialize_device('cpu')


def test_cuda_failure_does_not_start_service(monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError('CUDA unavailable')

    monkeypatch.setattr(launcher.ServiceSettings, 'from_env',
                        lambda: SimpleNamespace(device='cuda:0'))
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(ones=fail))
    monkeypatch.setattr(launcher, 'import_module',
                        lambda *args, **kwargs: pytest.fail('Service started after CUDA failure'))
    with pytest.raises(RuntimeError, match='CUDA unavailable'):
        launcher.run_service()


def child(code):
    return [sys.executable, "-B", "-u", "-X", "utf8", "-X", "faulthandler", "-c", code]


def test_runtime_log_mirrors_output_and_overwrites_only_between_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert RUNTIME_LOG.parent == Path(launcher.__file__).resolve().parents[1]
    log = tmp_path / "service-runtime.log"
    monkeypatch.setenv("P2PFORMER_API_KEY", "example-secret-never-logged")
    assert run_logged(child("print('marker-A')"), log) == 0
    assert "marker-A" in log.read_text(encoding="utf-8")
    capsys.readouterr()

    code = """import faulthandler, logging, os, sys, warnings
print('marker-B')
print('stderr-marker', file=sys.stderr)
os.write(1, b'native-stdout\\n')
os.write(2, b'native-stderr\\n')
logging.warning('logging-marker')
warnings.warn('warning-marker')
assert faulthandler.is_enabled()
raise RuntimeError('exception-marker')
"""
    assert run_logged(child(code), log) == 1
    contents = log.read_text(encoding="utf-8")
    console = capsys.readouterr().out
    assert contents.replace("\r\n", "\n") == console.replace("\r\n", "\n")
    for marker in ("marker-B", "stderr-marker", "native-stdout", "native-stderr", "logging-marker",
                   "warning-marker", "Traceback", "exception-marker", "Service exited with code 1"):
        assert marker in contents
    assert "marker-A" not in contents and "example-secret-never-logged" not in contents


def wait_for_log(process, log, marker):
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and process.poll() is None:
        if log.exists() and marker in log.read_text(encoding="utf-8"):
            return
        time.sleep(.02)
    pytest.fail(f"Log marker {marker!r} missing")


def test_running_log_cannot_be_overwritten(tmp_path):
    log = tmp_path / "service-runtime.log"
    command = child("from service.runtime_log import run_logged; import sys; "
                    "sys.exit(run_logged(sys.argv[2:], sys.argv[1]))")
    stop = tmp_path / "stop"
    worker = child("from pathlib import Path; import sys, time\n"
                   "print('ready-marker')\n"
                   "while not Path(sys.argv[1]).exists(): time.sleep(.02)\n"
                   "print('exit-marker')") + [str(stop)]
    with subprocess.Popen(command + [str(log)] + worker, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT) as process:
        try:
            wait_for_log(process, log, "ready-marker")
            with pytest.raises(RuntimeLogError, match="already be running"):
                run_logged(child("print('other-instance')"), log)
        finally:
            stop.touch()
            output, _ = process.communicate(timeout=10)
    assert process.returncode == 0
    assert b"exit-marker" in output
    assert "other-instance" not in log.read_text(encoding="utf-8")


def test_log_cannot_be_created(tmp_path):
    path = tmp_path / "directory-instead-of-log"
    path.mkdir()
    with pytest.raises(RuntimeLogError, match="Runtime logging failed"):
        run_logged(child("raise AssertionError('Child must not run')"), path)


def test_module_launch_uses_repository_path_from_other_directory(tmp_path):
    import shutil

    repo = tmp_path / "repo"
    service = repo / "service"
    service.mkdir(parents=True)
    for name in ("__init__.py", "__main__.py", "runtime_log.py", "config.py"):
        shutil.copyfile(Path(launcher.__file__).with_name(name), service / name)
    (service / "app.py").write_text("def main(): print('mock startup')\n", encoding="utf-8")
    (service / "fusion.py").write_text("FUSION_BUILD = 'test-build'\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(repo), "PYTHONDONTWRITEBYTECODE": "1", "P2PFORMER_DEVICE": "cpu",
           "P2PFORMER_API_KEY": "never-print-this-secret"}
    for key in tuple(env):
        if key.startswith("P2PFORMER_") and key not in {"P2PFORMER_DEVICE", "P2PFORMER_API_KEY"}:
            del env[key]
    result = subprocess.run([sys.executable, "-B", "-m", "service"], cwd=tmp_path, env=env,
                            capture_output=True, timeout=10, check=True)
    log = repo / RUNTIME_LOG.name
    contents = log.read_text(encoding="utf-8")
    assert not (tmp_path / RUNTIME_LOG.name).exists()
    assert "fusion_build=test-build fusion_policy=overlap" in contents
    assert "batch_audit=disabled" in contents and "never-print-this-secret" not in contents
    assert b"mock startup" in result.stdout and "mock startup" in contents


def test_console_interrupt_reaches_service_and_flushes_log(tmp_path):
    log = tmp_path / "service-runtime.log"
    command = child("from service.runtime_log import run_logged; import sys; "
                    "sys.exit(run_logged(sys.argv[2:], sys.argv[1]))")
    worker = child("import signal, time\n"
                   "from service.runtime_log import watch_windows_shutdown\n"
                   "signal.signal(signal.SIGINT, lambda *_: exit(0))\n"
                   "watch_windows_shutdown()\n"
                   "try:\n print('ready-marker')\n"
                   " deadline = time.monotonic() + 20\n"
                   " while time.monotonic() < deadline: time.sleep(.05)\n"
                   "finally:\n print('shutdown-marker')")
    launch = command + [str(log)] + worker
    if os.name == "nt":
        launch[0] = sys._base_executable
        # Generate the console event from a process in the same console as
        # the supervisor, even when the test runner has no attached console.
        controller = """import pathlib, signal, subprocess, sys, time
p = subprocess.Popen(sys.argv[2:], creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
try:
    log = pathlib.Path(sys.argv[1])
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if log.exists() and 'ready-marker' in log.read_text(encoding='utf-8'):
            break
        time.sleep(.02)
    else:
        raise RuntimeError('service did not become ready')
    p.send_signal(signal.CTRL_BREAK_EVENT)
    sys.exit(p.wait(timeout=10))
finally:
    if p.poll() is None:
        p.terminate()
"""
        startup = subprocess.STARTUPINFO()
        startup.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        startup.wShowWindow = subprocess.SW_HIDE
        result = subprocess.run(child(controller) + [str(log)] + launch,
                                creationflags=subprocess.CREATE_NEW_CONSOLE, startupinfo=startup,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=22)
        assert result.returncode == 0 and b"shutdown-marker" in result.stdout, result.stdout
        assert "shutdown-marker" in log.read_text(encoding="utf-8")
        return
    with subprocess.Popen(launch, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as process:
        try:
            wait_for_log(process, log, "ready-marker")
            process.send_signal(signal.SIGINT)
            output, _ = process.communicate(timeout=10)
        finally:
            if process.poll() is None:
                process.terminate()
    assert process.returncode == 0 and b"shutdown-marker" in output
    assert "shutdown-marker" in log.read_text(encoding="utf-8")
