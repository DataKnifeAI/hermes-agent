"""Cross-engine occupancy: llama.cpp and LiteRT-LM share one GPU.

Starting either stops the other. CPU-only llama.cpp is still stopped when
LiteRT takes the card — one GPU, one managed server. vLLM (optional 80 GB
sibling) is not imported here.
"""

from __future__ import annotations

from contextlib import suppress
import json
import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

# A recorded pid is only ours when psutil's create_time agrees with what the
# state file wrote: after a crash the number can be reused by a stranger.
_CREATE_TIME_TOLERANCE_S = 0.5


def _pid_identity_ok(pid: int, expected_create_time: object) -> bool:
    """True when ``pid`` is alive and its process create_time matches the record."""
    if pid <= 0 or expected_create_time is None:
        return False
    try:
        import psutil  # type: ignore

        if not psutil.pid_exists(pid):
            return False
        actual = psutil.Process(pid).create_time()
        return abs(actual - float(expected_create_time)) <= _CREATE_TIME_TOLERANCE_S
    except Exception:
        return False


def _owner_is_live_other(state: dict) -> bool:
    """True when a live Hermes process other than this one owns the recorded server."""
    try:
        owner = int(state.get("owner_pid") or 0)
    except (TypeError, ValueError):
        return False
    if owner <= 0 or owner == os.getpid():
        return False
    owner_ct = state.get("owner_create_time")
    if owner_ct is not None and not _pid_identity_ok(owner, owner_ct):
        return False
    try:
        import psutil  # type: ignore

        return psutil.pid_exists(owner)
    except Exception:
        return False


def stop_state_pid(path: Path, *, respect_owner: bool = False) -> int | None:
    """SIGTERM the pid recorded in a supervisor state file (and its children).

    Only that pid — never a port scan, never a process-name sweep. Missing,
    corrupt, or stale state is a no-op and the stale file is removed. The pid
    must match the recorded ``create_time``, so PID reuse can never kill a
    stranger. With ``respect_owner=True`` a server owned by another live Hermes
    process is left alone (its state file stays intact). Returns the pid that
    was signalled, or None.
    """
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, TypeError):
        path.unlink(missing_ok=True)
        return None
    if not isinstance(state, dict):
        path.unlink(missing_ok=True)
        return None
    try:
        pid = int(state.get("pid") or 0)
    except (TypeError, ValueError):
        pid = 0
    if pid <= 0:
        path.unlink(missing_ok=True)
        return None
    if respect_owner and _owner_is_live_other(state):
        return None
    if not _pid_identity_ok(pid, state.get("create_time")):
        # Stale record (crash, or the pid was reused): never signal it.
        path.unlink(missing_ok=True)
        return None
    path.unlink(missing_ok=True)
    _terminate_pid_tree(pid)
    return pid


def _terminate_pid_tree(pid: int) -> None:
    with suppress(Exception):
        import psutil  # type: ignore

        if not psutil.pid_exists(pid):
            return
        proc = psutil.Process(pid)
        children = proc.children(recursive=True)
        with suppress(Exception):
            proc.terminate()
        for child in children:
            with suppress(Exception):
                child.terminate()
        _gone, alive = psutil.wait_procs([proc, *children], timeout=15)
        for leftover in alive:
            with suppress(Exception):
                leftover.kill()


def stop_llama_engine() -> None:
    """Stop in-process llama-server, then a leftover from another Hermes process."""
    from hermes_cli.local_runtime.bootstrap import shutdown_local_runtime
    from hermes_cli.local_runtime.supervisor import state_path

    shutdown_local_runtime()
    stop_state_pid(state_path())


def stop_litert_engine() -> None:
    """Explicit stop (``hermes litert stop``): stop in-process serve, then the recorded pid."""
    from hermes_cli.litert_runtime.paths import state_path
    from hermes_cli.litert_runtime.supervisor import shutdown_litert_runtime

    shutdown_litert_runtime()
    stop_state_pid(state_path())
