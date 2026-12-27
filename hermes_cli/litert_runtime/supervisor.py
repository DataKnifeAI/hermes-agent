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
    LISTEN_PORT, LOOPBACK, NVIDIA_BACKEND, default_base_url, installed_model_path, last_error_path,
    listen_host, listen_port, litert_lm_executable, litert_lm_home, models_dir, runtimes_root,
    serve_config_path, server_log_path, state_path,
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


def write_serve_config(*, backend: str = NVIDIA_BACKEND, model_id: str = "",
                       model_ids: list[str] | None = None) -> Path:
    """Config for ``litert-lm serve``: TensorRT-RTX (``npu``), not WebGPU/CPU.

    Nightly ``serve`` has no ``--backend`` / ``--preload_model`` flags; backend
    comes from this file. Extra keys such as ``model_path`` are not in the
    CLI schema. ``max_num_tokens`` is the Hermes 64k agent floor, not LiteRT's
    256k marketing default. ``model_ids`` lists every servable model id (serve
    loads the requested one from its store); ``model_id`` is the single-id form.
    """
    del backend  # GPU-only; CPU LiteRT is a later PR
    ids: list[str] = []
    for mid in (model_ids if model_ids is not None else ([model_id] if model_id else [])):
        text = str(mid or "").strip()
        if text and text not in ids:
            ids.append(text)
    payload: dict = {
        "default": {
            "backend": NVIDIA_BACKEND,
            "max_num_tokens": _AGENT_MAX_NUM_TOKENS,
        },
    }
    if ids:
        payload["models"] = {
            mid: {
                "backend": NVIDIA_BACKEND,
                "max_num_tokens": _AGENT_MAX_NUM_TOKENS,
            }
            for mid in ids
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
    # Kept for forward compatibility: litert-lm nightly currently ignores this
    # and writes $HOME/.litert-lm/models/<id>/model.litertlm (see installed_model_path).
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
    from hermes_cli.local_engines import _pid_identity_ok

    path = state_path()
    if not path.exists():
        return None
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    if not isinstance(state, dict) or not state.get("base_url"):
        return None
    pid = int(state.get("pid") or 0)
    if not _pid_alive(pid):
        return None
    # A state record whose process identity no longer matches is stale.
    if state.get("create_time") is not None and not _pid_identity_ok(pid, state.get("create_time")):
        return None
    return state


def shutdown_litert_runtime() -> None:
    """Stop the in-process supervisor if any, then a recorded server this process owns."""
    global _SUPERVISOR
    with _LOCK:
        sup = _SUPERVISOR
        _SUPERVISOR = None
    if sup is not None:
        with suppress(Exception):
            sup.stop()
    from hermes_cli.local_engines import stop_state_pid

    # Teardown must never kill a server owned by another live Hermes process.
    stop_state_pid(state_path(), respect_owner=True)


def _link_staged(target: Path, dest: Path) -> Path:
    """Link the Hermes staging marker *dest* to *target*; tolerate filesystems without symlinks."""
    try:
        resolved = target.resolve()
    except OSError:
        resolved = target
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.resolve() == resolved:
            return dest
        dest.unlink(missing_ok=True)
        dest.symlink_to(resolved)
        return dest
    except OSError:
        # Windows without Developer Mode cannot create symlinks; the CLI's own
        # model store ($HOME/.litert-lm/models/<id>) already makes it staged + servable.
        logger.info("could not link staging marker %s → %s", dest, resolved)
        return resolved


def _stage_imported_file(model_id: str, filename: str, dest: Path) -> Path:
    """Point the staging marker at the imported ``.litertlm`` (CLI writes under ``~/.litert-lm``)."""
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    candidates = [installed_model_path(model_id)]
    for root in (runtimes_root(), litert_lm_home()):
        if root.is_dir():
            candidates.extend(root.rglob(filename))
    for hit in candidates:
        try:
            if hit.is_file() and hit.stat().st_size > 0:
                return _link_staged(hit, dest)
        except OSError:
            continue
    raise RuntimeError(
        f"import finished but {filename} is missing under {runtimes_root()} or {litert_lm_home()}"
    )


def import_model(model_id: str, *, python: str | None = "") -> Path:
    """Import one catalog ``.litertlm``; reuse a CLI-owned install instead of re-downloading."""
    entry = entry_for(model_id)
    if entry is None:
        raise RuntimeError(f"unknown LiteRT catalog id {model_id!r}")
    dest = model_file(model_id)
    filename = str(entry["filename"])
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    installed = installed_model_path(model_id)
    if installed.is_file() and installed.stat().st_size > 0:
        return _link_staged(installed, dest)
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
    return _stage_imported_file(model_id, filename, dest)


class LitertSupervisor:
    def __init__(self, *, model_id: str, port: int | None = None, host: str | None = None,
                 backend: str = NVIDIA_BACKEND) -> None:
        self.model_id = model_id
        self.port = int(port or LISTEN_PORT)
        self.host = host or LOOPBACK
        self.backend = backend
        self.base_url = default_base_url(self.port, self.host)
        self.proc: subprocess.Popen | None = None
        self._adopted = False
        self._adopted_pid = 0
        self._job = None
        self._log_handle = None
        self._stopping = False
        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.Lock()
        self._watchdog: threading.Thread | None = None
        self._restarts = 0

    @property
    def pid(self) -> int:
        if self.proc is not None:
            return self.proc.pid
        return self._adopted_pid

    @staticmethod
    def _existing_endpoint():
        try:
            from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint

            return resolve_litert_endpoint()
        except Exception:
            return None

    def _stop_replaced(self, existing) -> None:
        """Stop the recorded server serving a different model on our port (never a foreign one)."""
        from hermes_cli.local_engines import _owner_is_live_other, stop_state_pid

        path = state_path()
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            state = None
        served = existing.served_model_name or "another LiteRT-LM model"
        if not isinstance(state, dict) or int(state.get("pid") or 0) != int(existing.pid):
            raise RuntimeError(
                f"port {self.port} is already serving {served} (pid {existing.pid}) but no Hermes "
                "LiteRT server record owns it; stop that process first or use that model."
            )
        if _owner_is_live_other(state):
            raise RuntimeError(
                f"the LiteRT-LM server on port {self.port} ({served}) is owned by another Hermes "
                f"process (pid {state.get('owner_pid')}); switch the model there first."
            )
        stop_state_pid(path)
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if self._existing_endpoint() is None:
                return
            time.sleep(0.25)
        raise RuntimeError(f"LiteRT-LM server on port {self.port} did not stop in time")

    def start(self, timeout_s: int = READY_TIMEOUT_S, *, stop_other_engines: bool = True) -> None:
        from hermes_cli.local_engines import stop_llama_engine

        # Legacy one-GPU-one-server rule. On the pluggable LocalEngine seam the core
        # GPU-share (make_room / eject) owns cross-engine hand-off instead.
        if stop_other_engines:
            stop_llama_engine()
        with self._lifecycle_lock:
            self._stopping = False
            self._stop_event.clear()
            existing = self._existing_endpoint()
            if existing is not None and existing.port == self.port:
                if existing.served_model_name == self.model_id:
                    # Already serving this model: adopt it instead of spawning a second
                    # process (a duplicate start used to die on port bind while the old
                    # server answered health and state got overwritten with the dead pid).
                    self._adopted = True
                    self._adopted_pid = int(existing.pid)
                    self.base_url = existing.base_url
                    logger.info("adopting running litert-lm serve pid=%s port=%s", existing.pid, self.port)
                    return
                self._stop_replaced(existing)
            self._adopted = False
            self._adopted_pid = 0
            self._spawn()
        try:
            self._wait_health(timeout_s)
        except Exception:
            self._cleanup_failed_start()
            raise
        self._write_state()
        self._watchdog = threading.Thread(target=self._watch, daemon=True, name="litert-supervisor")
        self._watchdog.start()

    def _spawn(self) -> None:
        from hermes_cli.local_runtime.processes import spawn_server

        if not venv_ready():
            install_venv()
        from hermes_cli.litert_runtime.catalog import staged_model_ids

        model_ids = [self.model_id] + [mid for mid in staged_model_ids() if mid != self.model_id]
        config_path = write_serve_config(backend=self.backend, model_ids=model_ids)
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

    def _write_state(self) -> None:
        import psutil
        from gateway.status import get_process_start_time
        from utils import atomic_json_write

        proc = psutil.Process(self.proc.pid)
        owner = psutil.Process(os.getpid())
        payload = {
            "base_url": self.base_url, "api_key": "", "pid": proc.pid,
            "create_time": proc.create_time(), "start_time": get_process_start_time(proc.pid),
            "executable": proc.exe(), "owner_pid": owner.pid,
            "owner_create_time": owner.create_time(),
            "owner_start_time": get_process_start_time(owner.pid),
            "served_model_name": self.model_id, "port": self.port,
        }
        path = state_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json_write(path, payload, mode=0o600)

    def _unlink_own_state(self) -> None:
        """Remove the state record only when it points at this supervisor's own process."""
        if self.proc is None:
            return
        path = state_path()
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if isinstance(state, dict) and int(state.get("pid") or 0) == self.proc.pid:
            path.unlink(missing_ok=True)

    def _url(self, path: str) -> str:
        return f"http://{self.host}:{self.port}{path}"

    def _serves_model(self) -> bool:
        try:
            with urllib.request.urlopen(self._url("/v1/models"), timeout=3) as response:
                if response.status != 200:
                    return False
                payload = json.loads(response.read().decode("utf-8", "replace"))
        except (urllib.error.URLError, OSError, TimeoutError, ValueError):
            return False
        rows = payload.get("data") if isinstance(payload, dict) else None
        ids = {str(row.get("id")) for row in (rows or []) if isinstance(row, dict)}
        return self.model_id in ids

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
            if self._serves_model():
                return
            time.sleep(1)
        raise TimeoutError(
            f"litert-lm serve did not list {self.model_id} on {self._url('/v1/models')} "
            f"after {timeout_s}s (log: {server_log_path()})"
        )

    def _cleanup_failed_start(self) -> None:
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
            self._unlink_own_state()
            if self._job is not None:
                with suppress(Exception):
                    self._job.close()
                self._job = None
            if self._log_handle:
                with suppress(Exception):
                    self._log_handle.close()
                self._log_handle = None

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
                self._write_state()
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
                self._unlink_own_state()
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


def ensure_started(model_id: str, *, config: dict | None = None, timeout_s: float | None = None,
                   stop_other_engines: bool = True) -> LitertSupervisor:
    global _SUPERVISOR
    if config is None:
        from hermes_cli.config import load_config

        config = load_config()
    port = listen_port(config)
    host = listen_host(config)
    with _LOCK:
        sup = _SUPERVISOR
        if sup is not None and sup.model_id == model_id and sup.port == port:
            if sup._adopted or (sup.proc is not None and sup.proc.poll() is None):
                return sup
        if sup is not None:
            sup.stop()
        _SUPERVISOR = LitertSupervisor(model_id=model_id, port=port, host=host)
    _SUPERVISOR.start(timeout_s or READY_TIMEOUT_S, stop_other_engines=stop_other_engines)
    return _SUPERVISOR
