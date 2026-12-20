"""Supervision of one ``litert-lm serve`` process."""

from __future__ import annotations

from contextlib import suppress
import json
import logging
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from hermes_cli.litert_runtime.catalog import entry_for, huggingface_import_argv, model_file
from hermes_cli.litert_runtime.paths import (
    LISTEN_PORT, LOOPBACK, NVIDIA_BACKEND, default_base_url, last_error_path, listen_host,
    listen_port, litert_lm_executable, models_dir, runtimes_root, serve_config_path,
    server_log_path, state_path,
)
from hermes_cli.litert_runtime.venv import install_venv, venv_ready

logger = logging.getLogger(__name__)

READY_TIMEOUT_S = 180
_RESTART_BACKOFF_S = (1, 5, 15, 60)


def write_last_error(message: str) -> None:
    path = last_error_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"error": message}, ensure_ascii=False), encoding="utf-8")


# Hermes tool-loop floor is 64k; LiteRT's 256k default fills a 24 GB card
# once desktop/compositor VRAM is counted (Q4 @ 256k is 21.6 GiB on a 4090).
_AGENT_MAX_NUM_TOKENS = 65_536


def write_serve_config(*, backend: str = NVIDIA_BACKEND, model_id: str = "") -> Path:
    """Config for ``litert-lm serve``: TensorRT-RTX (``npu``), not WebGPU/CPU.

    Nightly ``serve`` has no ``--backend`` / ``--preload_model`` flags; backend
    comes from this file. Extra keys such as ``model_path`` are not in the
    CLI schema. ``max_num_tokens`` is the Hermes 64k agent floor, not LiteRT's
    256k marketing default.
    """
    del backend  # GPU-only; CPU LiteRT is a later PR
    payload: dict = {
        "default": {
            "backend": NVIDIA_BACKEND,
            "max_num_tokens": _AGENT_MAX_NUM_TOKENS,
        },
    }
    if model_id:
        payload["models"] = {
            str(model_id): {
                "backend": NVIDIA_BACKEND,
                "max_num_tokens": _AGENT_MAX_NUM_TOKENS,
            },
        }
    path = serve_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def serve_argv(
    exe: Path, *, host: str = LOOPBACK, port: int = LISTEN_PORT,
    config_path: Path | None = None, backend: str = NVIDIA_BACKEND,
    model_path: Path | None = None,
) -> list[str]:
    del backend, model_path  # GPU-only via config; nightly serve has no --backend
    cmd = [str(exe), "serve", f"--host={host}", f"--port={int(port)}"]
    if config_path is not None:
        cmd.append(f"--config={config_path}")
    return cmd


def child_env(base: dict[str, str] | None = None) -> dict[str, str]:
    from hermes_cli.local_runtime.processes import server_child_env

    env = server_child_env(base or os.environ)
    env["LITERT_LM_HOME"] = str(runtimes_root())
    return env


def _pid_alive(pid: int) -> bool:
    if not pid or pid < 0:
        return False
    with suppress(Exception):
        import psutil  # type: ignore

        return psutil.pid_exists(pid)
    return True


def read_state() -> dict | None:
    path = state_path()
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(state, dict) or not state.get("base_url"):
        return None
    if not _pid_alive(int(state.get("pid") or 0)):
        return None
    return state


def shutdown_litert_runtime() -> None:
    """Stop the in-process supervisor if any, then the recorded pid."""
    global _SUPERVISOR
    with _LOCK:
        sup = _SUPERVISOR
        _SUPERVISOR = None
    if sup is not None:
        with suppress(Exception):
            sup.stop()
    from hermes_cli.local_engines import stop_state_pid

    stop_state_pid(state_path())


def _stage_imported_file(filename: str, dest: Path) -> Path:
    """Point ``dest`` at the imported ``.litertlm`` (CLI writes under LITERT_LM_HOME)."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    roots = [runtimes_root()]
    home_cache = Path.home() / ".litert-lm"
    if home_cache.is_dir():
        roots.append(home_cache)
    for root in roots:
        if not root.is_dir():
            continue
        for hit in root.rglob(filename):
            if not hit.is_file() or hit.stat().st_size <= 0:
                continue
            dest.parent.mkdir(parents=True, exist_ok=True)
            resolved = hit.resolve()
            if dest.exists() and dest.resolve() == resolved:
                return dest
            dest.unlink(missing_ok=True)
            dest.symlink_to(resolved)
            return dest
    raise RuntimeError(f"import finished but {filename} is missing under {runtimes_root()}")


def import_model(model_id: str, *, python: str | None = "") -> Path:
    """Import one catalog ``.litertlm`` into the isolated LiteRT home."""
    entry = entry_for(model_id)
    if entry is None:
        raise RuntimeError(f"unknown LiteRT catalog id {model_id!r}")
    dest = model_file(model_id)
    filename = str(entry["filename"])
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    if not venv_ready():
        install_venv(python=python)
    exe = litert_lm_executable()
    models_dir().mkdir(parents=True, exist_ok=True)
    log = server_log_path()
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = huggingface_import_argv(exe, entry)
    logger.info("LiteRT import: %s", " ".join(cmd))
    with log.open("ab") as handle:
        handle.write(f"+ {' '.join(cmd)}\n".encode())
        handle.flush()
        proc = subprocess.run(
            cmd, stdout=handle, stderr=subprocess.STDOUT, cwd=str(runtimes_root()),
            env=child_env(),
        )
    if proc.returncode != 0:
        raise RuntimeError(f"litert-lm import failed rc={proc.returncode} (log: {log})")
    return _stage_imported_file(filename, dest)


class LitertSupervisor:
    def __init__(self, *, model_id: str, port: int | None = None, host: str | None = None,
                 backend: str = NVIDIA_BACKEND) -> None:
        self.model_id = model_id
        self.port = int(port or LISTEN_PORT)
        self.host = host or LOOPBACK
        self.backend = backend
        self.base_url = default_base_url(self.port)
        self.proc: subprocess.Popen | None = None
        self._job = None
        self._log_handle = None
        self._stopping = False
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._watchdog: threading.Thread | None = None
        self._restarts = 0

    def start(self, timeout_s: int = READY_TIMEOUT_S) -> None:
        from hermes_cli.local_engines import stop_llama_engine

        stop_llama_engine()
        with self._lifecycle_lock:
            self._stopping = False
            self._stop_event.clear()
            self._spawn()
        self._wait_health(timeout_s)
        self._watchdog = threading.Thread(target=self._watch, daemon=True, name="litert-supervisor")
        self._watchdog.start()

    def _spawn(self) -> None:
        from hermes_cli.local_runtime.processes import spawn_server

        if not venv_ready():
            install_venv()
        config_path = write_serve_config(backend=self.backend, model_id=self.model_id)
        cmd = serve_argv(
            litert_lm_executable(), host=self.host, port=self.port,
            config_path=config_path, backend=self.backend,
            model_path=model_file(self.model_id),
        )
        log_path = server_log_path()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_handle = log_path.open("ab")
        # Detach: ``hermes litert start`` is one-shot. owned=True would SIGTERM
        # the server when this CLI process exits (llama.cpp keeps owned=True
        # because the gateway process stays alive).
        self.proc, self._job = spawn_server(
            cmd, owned=False, stdout=self._log_handle, stderr=subprocess.STDOUT,
            cwd=str(runtimes_root()), env=child_env(), start_new_session=True,
        )
        logger.info("litert-lm serve spawned pid=%s port=%s", self.proc.pid, self.port)
        self._write_state()

    def _write_state(self) -> None:
        import psutil
        from gateway.status import get_process_start_time
        from utils import atomic_json_write

        proc = psutil.Process(self.proc.pid)
        payload = {
            "base_url": self.base_url, "api_key": "", "pid": proc.pid,
            "create_time": proc.create_time(), "start_time": get_process_start_time(proc.pid),
            "executable": proc.exe(), "owner_pid": os.getpid(),
            "served_model_name": self.model_id, "port": self.port,
        }
        path = state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(path, payload, mode=0o600)

    def _url(self, path: str) -> str:
        return f"http://{LOOPBACK}:{self.port}{path}"

    def _wait_health(self, timeout_s: int) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if self._stop_event.is_set():
                raise RuntimeError("litert-lm serve startup cancelled")
            if self.proc and self.proc.poll() is not None:
                raise RuntimeError(
                    f"litert-lm serve exited rc={self.proc.returncode} during startup "
                    f"(log: {server_log_path()})"
                )
            with suppress(urllib.error.URLError, OSError, TimeoutError):
                with urllib.request.urlopen(self._url("/v1/models"), timeout=3) as response:
                    if response.status == 200:
                        return
            time.sleep(1)
        raise TimeoutError(f"litert-lm serve not healthy after {timeout_s}s (log: {server_log_path()})")

    def _watch(self) -> None:
        while not self._stopping:
            proc = self.proc
            if proc is None:
                return
            rc = proc.poll()
            if rc is None:
                time.sleep(2)
                continue
            if self._stopping:
                return
            backoff = _RESTART_BACKOFF_S[min(self._restarts, len(_RESTART_BACKOFF_S) - 1)]
            logger.warning("litert-lm serve exited rc=%s; restart #%s in %ss", rc, self._restarts + 1, backoff)
            if self._stop_event.wait(backoff):
                return
            self._restarts += 1
            try:
                with self._lifecycle_lock:
                    if self._stopping:
                        return
                    self._spawn()
                self._wait_health(READY_TIMEOUT_S)
            except Exception as exc:
                logger.error("litert-lm serve restart failed: %s", exc)
                write_last_error(str(exc))

    def stop(self) -> None:
        with self._lifecycle_lock:
            self._stopping = True
            self._stop_event.set()
            try:
                if self.proc and self.proc.poll() is None:
                    self.proc.terminate()
                    with suppress(subprocess.TimeoutExpired):
                        self.proc.wait(timeout=15)
                    if self.proc.poll() is None:
                        self.proc.kill()
            finally:
                if self._job is not None:
                    with suppress(Exception):
                        self._job.close()
                    self._job = None
                if self._log_handle:
                    with suppress(Exception):
                        self._log_handle.close()
                    self._log_handle = None


_LOCK = threading.Lock()
_SUPERVISOR: LitertSupervisor | None = None


def ensure_started(model_id: str, *, config: dict | None = None) -> LitertSupervisor:
    global _SUPERVISOR
    if config is None:
        from hermes_cli.config import load_config

        config = load_config()
    port = listen_port(config)
    host = listen_host(config)
    with _LOCK:
        if _SUPERVISOR is not None and _SUPERVISOR.proc and _SUPERVISOR.proc.poll() is None:
            if _SUPERVISOR.model_id == model_id and _SUPERVISOR.port == port:
                return _SUPERVISOR
            _SUPERVISOR.stop()
        _SUPERVISOR = LitertSupervisor(model_id=model_id, port=port, host=host)
    _SUPERVISOR.start()
    return _SUPERVISOR
