"""Run the SymPy solvers in a separate worker process with a hard wall-clock timeout.

SymPy can run for a very long time on some inputs (e.g. a hard integral or a huge polynomial),
and Python cannot interrupt that from another thread. To keep the web server responsive, every
solve goes to one long-lived child process (``python -m pipeline.safe_solve --worker``). If a
solve takes longer than the timeout, the child is killed and restarted, and the caller gets an
"error" result instead of hanging.

The worker is started as its own module rather than via ``multiprocessing.Process`` so it never
re-imports the caller's ``__main__`` script (which breaks scripts without a main guard on Windows).
Solves are serialized through one worker; time spent waiting for it counts toward the caller's
timeout. The worker exits on its own when the parent process goes away (its stdin pipe closes), and
a watchdog inside the worker ends any solve that outlives its time limit even if the parent is gone.
If the worker cannot be started, solves run in-process (without the time limit) and starting the
worker is retried after a short back-off.
"""

from __future__ import annotations

import atexit
import faulthandler
import os
import subprocess
import sys
import threading
import time
from multiprocessing.connection import Client, Connection, Listener
from pathlib import Path

from pipeline.latex_solver import LatexSolveResult, solve_latex
from pipeline.solver import SolveResult, TokenSpec, solve_symbol_sequence

SOLVE_TIMEOUT_SECONDS = 10.0
MAX_LATEX_CHARS = 1000
_STARTUP_TIMEOUT_SECONDS = 60.0
_RESTART_BACKOFF_SECONDS = 30.0
_WORKER_SELF_DESTRUCT_MARGIN_SECONDS = 5.0
_PROJECT_ROOT = Path(__file__).resolve().parent.parent

_FUNCS = {"latex": solve_latex, "symbols": solve_symbol_sequence}


def _run_in_process(kind: str, arg: object) -> tuple[str, object]:
    try:
        return "ok", _FUNCS[kind](arg)
    except Exception as exc:  # noqa: BLE001 - same contract as the worker: report, don't raise
        return "exc", f"{type(exc).__name__}: {exc}"


def _exit_when_parent_dies() -> None:
    """Block on stdin; the parent never writes again, so EOF means it closed the pipe or died."""
    try:
        sys.stdin.read()
    finally:
        os._exit(0)


def _worker_loop(address: tuple[str, int], authkey: bytes) -> None:
    threading.Thread(target=_exit_when_parent_dies, daemon=True).start()
    with Client(address, authkey=authkey) as conn:
        conn.send(("ready", None))
        while True:
            try:
                kind, arg, timeout = conn.recv()
            except (EOFError, OSError):
                return
            # Backstop for when the parent cannot kill us (it died mid-solve): a C-level watchdog
            # that needs no GIL, so it fires even during one long big-integer operation.
            faulthandler.dump_traceback_later(timeout + _WORKER_SELF_DESTRUCT_MARGIN_SECONDS, exit=True)
            try:
                reply = ("ok", _FUNCS[kind](arg))
            except BaseException as exc:  # noqa: BLE001 - report every failure back to the caller
                reply = ("exc", f"{type(exc).__name__}: {exc}")
            finally:
                faulthandler.cancel_dump_traceback_later()
            conn.send(reply)


class _SolverWorker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._conn: Connection | None = None
        self._start_failed_at: float | None = None

    def _start(self) -> None:
        authkey = os.urandom(32)
        with Listener(("127.0.0.1", 0), authkey=authkey) as listener:
            self._proc = subprocess.Popen(
                [sys.executable, "-m", "pipeline.safe_solve", "--worker", str(listener.address[1])],
                cwd=str(_PROJECT_ROOT),
                stdin=subprocess.PIPE,
                env={**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, [str(_PROJECT_ROOT), os.environ.get("PYTHONPATH")]))},
            )
            assert self._proc.stdin is not None
            # Keep stdin open afterwards: the worker exits when this pipe closes (e.g. the server dies).
            self._proc.stdin.write(authkey.hex().encode() + b"\n")
            self._proc.stdin.flush()

            # Listener.accept() blocks forever, so accept in a thread and watch for the child dying.
            result: dict = {}
            t = threading.Thread(target=lambda: result.setdefault("conn", listener.accept()), daemon=True)
            t.start()
            deadline = time.monotonic() + _STARTUP_TIMEOUT_SECONDS
            while t.is_alive() and self._proc.poll() is None and time.monotonic() < deadline:
                t.join(0.05)
            conn = result.get("conn")
            if conn is None or not conn.poll(_STARTUP_TIMEOUT_SECONDS) or conn.recv()[0] != "ready":
                self._kill()
                raise RuntimeError("solver worker failed to start")
            self._conn = conn

    def _kill(self) -> None:
        if self._conn is not None:
            self._conn.close()
        if self._proc is not None:
            if self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(timeout=5)
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        self._proc = self._conn = None

    def shutdown(self) -> None:
        got_lock = self._lock.acquire(timeout=1.0)
        try:
            self._kill()
        finally:
            if got_lock:
                self._lock.release()

    def call(self, kind: str, arg: object, timeout: float) -> tuple[str, object]:
        """Return ("ok", result), ("exc", message) or ("timeout", None) within about `timeout` seconds."""
        deadline = time.monotonic() + timeout
        # Waiting for another request's solve counts toward this caller's time limit.
        if not self._lock.acquire(timeout=max(timeout, 0.0)):
            return "timeout", None
        run_in_process = False
        try:
            if self._proc is None or self._proc.poll() is not None:
                self._kill()
                backing_off = (
                    self._start_failed_at is not None
                    and time.monotonic() - self._start_failed_at < _RESTART_BACKOFF_SECONDS
                )
                if backing_off:
                    run_in_process = True
                else:
                    try:
                        self._start()
                        self._start_failed_at = None
                    except Exception as exc:  # noqa: BLE001
                        # Degrade gracefully rather than fail every solve; retry after the back-off.
                        self._start_failed_at = time.monotonic()
                        print(f"[safe_solve] {exc}; solving in-process without a time limit for now.", file=sys.stderr)
                        run_in_process = True
            if not run_in_process:
                assert self._conn is not None
                try:
                    self._conn.send((kind, arg, timeout))
                    if self._conn.poll(max(deadline - time.monotonic(), 0.0)):
                        return self._conn.recv()
                except (EOFError, OSError) as exc:
                    self._kill()
                    return "exc", f"Solver process crashed: {exc}"
                self._kill()
                return "timeout", None
        finally:
            self._lock.release()
        # Fallback path: outside the lock, so one slow in-process solve doesn't block every other caller.
        return _run_in_process(kind, arg)


_worker = _SolverWorker()
atexit.register(_worker.shutdown)


def _timeout_msg(timeout: float) -> str:
    return f"Solving took longer than {timeout:g}s and was stopped. Try a smaller or simpler expression."


def solve_latex_safe(raw_latex: str, timeout: float = SOLVE_TIMEOUT_SECONDS) -> LatexSolveResult:
    if len(raw_latex) > MAX_LATEX_CHARS:
        return LatexSolveResult(
            latex=raw_latex[:80] + "…",
            sympy_expression="",
            kind="error",
            result_text="",
            error=f"Expression is too long (max {MAX_LATEX_CHARS} characters).",
        )
    status, payload = _worker.call("latex", raw_latex, timeout)
    if status == "ok":
        return payload  # type: ignore[return-value]
    msg = _timeout_msg(timeout) if status == "timeout" else str(payload)
    return LatexSolveResult(latex=raw_latex, sympy_expression="", kind="error", result_text="", error=msg)


def solve_symbol_sequence_safe(
    raw_input: list[str | TokenSpec | dict], timeout: float = SOLVE_TIMEOUT_SECONDS
) -> SolveResult:
    status, payload = _worker.call("symbols", list(raw_input), timeout)
    if status == "ok":
        return payload  # type: ignore[return-value]
    msg = _timeout_msg(timeout) if status == "timeout" else str(payload)
    classes = [
        t.class_name if isinstance(t, TokenSpec) else (str(t.get("class_name", "")) if isinstance(t, dict) else str(t))
        for t in raw_input
    ]
    return SolveResult(
        resolved_classes=classes,
        display_expression="",
        sympy_expression="",
        kind="error",
        result_text="",
        exact_latex="",
        error=msg,
    )


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] == "--worker":
    _worker_loop(("127.0.0.1", int(sys.argv[2])), bytes.fromhex(sys.stdin.readline().strip()))
