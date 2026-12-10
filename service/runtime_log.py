"""Run the service with one process-level, mirrored output stream."""
import codecs
import os
import queue
import signal
import subprocess
import sys
import threading
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


RUNTIME_LOG = Path(__file__).resolve().parents[1] / "service-runtime.log"


class RuntimeLogError(RuntimeError):
    """The service could not start or continue with its runtime log."""


@contextmanager
def _exclusive_run(path):
    # Keep the lock file in place between runs. Unlinking it could let two
    # processes open and lock different files at the same pathname.
    with path.with_name(path.name + ".lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeLogError(f"Cannot lock {path}. Another service may already be running.") from exc
        yield lock.fileno()


def run_logged(command, path=RUNTIME_LOG):
    """Own the log until the child has exited and its output has drained."""
    path = Path(path).resolve()
    try:
        with _exclusive_run(path) as lock_fd, path.open("wb") as log:
            return _mirror_process(command, path, log, lock_fd)
    except OSError as exc:
        raise RuntimeLogError(f"Runtime logging failed for {path}: {exc}") from exc


def _mirror_process(command, path, log, lock_fd):
    # Use text output for the terminal, particularly the Windows console.
    # The log itself preserves all bytes, including native writes.
    decode = codecs.getincrementaldecoder("utf-8")(errors="replace")
    terminal = sys.stdout

    def mirror(data, final=False):
        nonlocal terminal
        log.write(data)
        log.flush()
        if terminal is not None:
            try:
                terminal.write(decode.decode(data, final))
                terminal.flush()
            except OSError:
                terminal = None

    def note(message):
        mirror((message + "\n").encode("utf-8"))

    process = None
    requested_signal = None
    signal_error = None

    def handle_signal(signum, frame):
        nonlocal requested_signal, signal_error
        requested_signal = signum
        if process is not None and process.poll() is None:
            try:
                if os.name == "nt":
                    process.stdin.close()
                else:
                    process.send_signal(signum)
            except ProcessLookupError:
                pass
            except OSError as exc:
                signal_error = exc

    signals = ((signal.SIGINT, signal.SIGBREAK) if os.name == "nt"
               else (signal.SIGINT, signal.SIGTERM))
    original_handlers = {}
    try:
        for signum in signals:
            original_handlers[signum] = signal.signal(signum, handle_signal)
        note(f"Service starting at {datetime.now().astimezone().isoformat()} "
             f"repository={RUNTIME_LOG.parent} python={sys.executable} log={path}")
        if requested_signal is not None:
            note("Service startup interrupted before launching the server")
            return 128 + requested_signal
        # On POSIX the child keeps the same lock if the launcher is abruptly
        # killed. On Windows the child watches the parent-owned stdin pipe.
        options = (dict(stdin=subprocess.PIPE, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                   if os.name == "nt" else dict(start_new_session=True, pass_fds=(lock_fd,)))
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, **options)
        if requested_signal is not None:
            handle_signal(requested_signal, None)
        if os.name == "nt":
            # A blocking ReadFile on the main thread can delay Python's
            # console signal handler indefinitely when the server is idle.
            _mirror_windows_pipe(process.stdout, mirror)
        else:
            with process.stdout:
                for data in iter(process.stdout.read1, b""):
                    mirror(data)
        code = process.wait()
        if signal_error is not None:
            note(f"Could not forward service shutdown signal: {signal_error}")
        mirror(b"", final=True)
        note(f"Service exited with code {code}")
        return code if code >= 0 else 128 - code
    finally:
        if process is not None and process.poll() is None:
            process.kill()
            process.wait()
        if process is not None and process.stdin is not None:
            process.stdin.close()
        for signum, handler in original_handlers.items():
            signal.signal(signum, handler)


def watch_windows_shutdown():
    if os.name == "nt":
        import _thread

        def wait_for_parent():
            os.read(0, 1)
            _thread.interrupt_main()

        threading.Thread(target=wait_for_parent, name="service-shutdown-watcher", daemon=True).start()


def _mirror_windows_pipe(pipe, mirror):
    chunks = queue.Queue(maxsize=16)
    stopped = threading.Event()

    def put(item):
        while not stopped.is_set():
            try:
                chunks.put(item, timeout=.1)
                return
            except queue.Full:
                pass

    def read():
        try:
            with pipe:
                for data in iter(pipe.read1, b""):
                    put(data)
                    if stopped.is_set():
                        return
        except OSError as exc:
            put(exc)
        finally:
            put(None)

    reader = threading.Thread(target=read, name="service-output-reader", daemon=True)
    reader.start()
    try:
        while True:
            try:
                item = chunks.get(timeout=.1)
            except queue.Empty:
                continue
            if item is None:
                return
            if isinstance(item, OSError):
                raise item
            mirror(item)
    finally:
        stopped.set()
