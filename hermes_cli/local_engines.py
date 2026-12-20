"""Cross-engine occupancy: llama.cpp and LiteRT-LM share one GPU.

Starting either stops the other. CPU-only llama.cpp is still stopped when
LiteRT takes the card — one GPU, one managed server. vLLM (optional 80 GB
sibling) is not imported here.
"""

from __future__ import annotations

from contextlib import suppress
import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def stop_state_pid(path: Path) -> int | None:
    """SIGTERM the pid recorded in a supervisor state file (and its children).

    Only that pid — never a port scan, never a process-name sweep. Missing or
    stale state is a no-op. Returns the pid that was signalled, or None.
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
    pid = int(state.get("pid") or 0)
    path.unlink(missing_ok=True)
    if pid <= 0:
        return None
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
    """Stop in-process litert-lm serve, then a leftover from another Hermes process."""
    from hermes_cli.litert_runtime.paths import state_path
    from hermes_cli.litert_runtime.supervisor import shutdown_litert_runtime

    shutdown_litert_runtime()
    stop_state_pid(state_path())
