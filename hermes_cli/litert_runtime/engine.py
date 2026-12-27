"""LiteRT-LM presented as a :class:`LocalEngine` (pluggable local engines seam).

Upstream's pluggable local-engine interface (``agent.local_engine.LocalEngine`` +
``agent.local_engine_registry``, registered through ``ctx.register_local_engine``) addresses
non-llama.cpp engine models by qualified id (``litert:<catalog id>``) and calls back into the
engine for availability, model listing, readiness, load/eject and server start/stop.  This
module is that adapter for the managed LiteRT-LM runtime: every method delegates to
``probe`` / ``catalog`` / ``supervisor`` / ``endpoint`` / ``local_engines`` — no LiteRT logic
lives here (same shape as upstream's ``LlamaCppEngine``).

On a Hermes build without the seam the module still imports: the value types below mirror the
upstream dataclasses so callers and tests can use them structurally, and ``register_in_tree()``
is a no-op while the branch's legacy ``litert`` provider wiring stays in charge.
"""

from __future__ import annotations

import json
import logging
import math
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

logger = logging.getLogger(__name__)

ENGINE_NAME = "litert"
ENGINE_DISPLAY_NAME = "LiteRT-LM"
# Supervisor's agent max_num_tokens (the 64k Hermes tool-loop floor) is the window LiteRT serves.
CONTEXT_LENGTH = 65_536
_VRAM_HEADROOM = 1.1
_PROBE_TTL_S = 120.0
_probe_cache: tuple[float, Any] | None = None

try:  # upstream pluggable-engine seam (local engines PR) present
    from agent.local_engine import (  # type: ignore[import-not-found]
        EngineAvailability, EngineBusy, EngineEndpoint, EngineField, EngineForm, EngineModel,
        EngineState, EngineStatus, EngineUnavailable, LocalEngine,
    )

    SEAM_PRESENT = True
except Exception:  # no seam on this build: bind structural mirrors of the upstream value types
    SEAM_PRESENT = False
    EngineState = Literal["stopped", "not_running", "unloaded", "loading", "loaded", "unknown"]

    @dataclass(frozen=True)
    class EngineAvailability:  # type: ignore[no-redef]
        installed: bool
        version: str | None = None
        update_available: bool = False
        reason: str | None = None

    @dataclass(frozen=True)
    class EngineModel:  # type: ignore[no-redef]
        id: str
        display_name: str
        state: EngineState = "unknown"
        size_bytes: int | None = None
        context_length: int | None = None
        vision: bool | None = None
        detail: str | None = None

    @dataclass(frozen=True)
    class EngineEndpoint:  # type: ignore[no-redef]
        base_url: str
        api_key: str

    @dataclass(frozen=True)
    class EngineStatus:  # type: ignore[no-redef]
        server_running: bool
        stopped: bool = False
        detail: str | None = None

    @dataclass(frozen=True)
    class EngineField:  # type: ignore[no-redef]
        key: str
        label: str
        type: Literal["str", "int", "bool", "path", "choice"] = "str"
        default: Any = None
        required: bool = False
        help: str | None = None
        choices: tuple[str, ...] = ()

    @dataclass(frozen=True)
    class EngineForm:  # type: ignore[no-redef]
        title: str
        fields: tuple[EngineField, ...]
        submit_label: str = "Add"

    class EngineUnavailable(RuntimeError):  # type: ignore[no-redef]
        """The engine cannot serve the request now; the message is user-facing."""

    class EngineBusy(RuntimeError):  # type: ignore[no-redef]
        """The engine is mid-operation (loading, starting); retry later."""

    class LocalEngine:  # type: ignore[no-redef]
        """Structural mirror of the upstream ``LocalEngine`` ABC (no seam on this build)."""

        @property
        def name(self) -> str:
            raise NotImplementedError

        @property
        def display_name(self) -> str:
            return self.name

        def is_available(self) -> bool:
            return self.availability().installed


def seam_available() -> bool:
    """True when this Hermes build ships the pluggable local-engine seam."""
    return SEAM_PRESENT


def _probe_snapshot():
    """Cached NVIDIA probe for picker-paint reads (``availability``/``list_models``)."""
    global _probe_cache
    now = time.monotonic()
    if _probe_cache is not None and now - _probe_cache[0] < _PROBE_TTL_S:
        return _probe_cache[1]
    from hermes_cli.litert_runtime.probe import probe_nvidia

    try:
        probe = probe_nvidia()
    except Exception:  # health: allow BLE001 -- a probe failure reads as unavailable
        logger.debug("LiteRT-LM nvidia probe raised", exc_info=True)
        probe = None
    _probe_cache = (now, probe)
    return probe


def invalidate_probe_cache() -> None:
    """Drop the cached probe (tests, and after an install that just enabled the engine)."""
    global _probe_cache
    _probe_cache = None


def _row_size_bytes(row: dict[str, Any]) -> int | None:
    try:
        return int(round(float(row.get("disk_gb") or 0) * 1e9)) or None
    except (TypeError, ValueError):
        return None


def _model_from_row(row: dict[str, Any], state: str) -> EngineModel:
    mid = str(row["id"])
    return EngineModel(
        id=mid, display_name=str(row.get("name") or mid), state=state,  # type: ignore[arg-type]
        size_bytes=_row_size_bytes(row), context_length=CONTEXT_LENGTH, vision=True,
    )


def _enabled() -> bool:
    try:
        from hermes_cli.config import load_config_readonly

        section = (load_config_readonly() or {}).get("local_runtime") or {}
        return bool(((section.get("litert") or {}) if isinstance(section, dict) else {}).get("enabled"))
    except Exception:
        return False


def _set_enabled(enabled: bool) -> None:
    """Persist ``local_runtime.litert.enabled`` (mirrors the llama.cpp engine's writer)."""
    from hermes_cli import config as config_mod
    from hermes_cli.config_backend import CONFIG_MUTATION_LOCK

    with CONFIG_MUTATION_LOCK:
        config = config_mod.load_config()
        lr = config.setdefault("local_runtime", {})
        litert = lr.setdefault("litert", {})
        if isinstance(litert, dict):
            litert["enabled"] = bool(enabled)
        config_mod.save_config(config)


def _installed_version() -> str | None:
    """Version of the isolated ``litert-lm-nightly`` wheel, from its dist-info dir."""
    from hermes_cli.litert_runtime.paths import venv_dir

    try:
        for pattern in ("lib/python*/site-packages", "Lib/site-packages"):
            for site in sorted(venv_dir().glob(pattern)):
                for dist in sorted(site.glob("litert_lm_nightly-*.dist-info")):
                    m = re.match(r"litert_lm_nightly-(.+?)\.dist-info$", dist.name)
                    if m:
                        return m.group(1)
    except OSError:
        pass
    return None


class LitertLocalEngine(LocalEngine):
    """The managed LiteRT-LM runtime as a pluggable local engine (``litert``)."""

    @property
    def name(self) -> str:
        return ENGINE_NAME

    @property
    def display_name(self) -> str:
        return ENGINE_DISPLAY_NAME

    def availability(self) -> EngineAvailability:
        from hermes_cli.litert_runtime.probe import host_supported
        from hermes_cli.litert_runtime.venv import venv_ready

        ok_host, host_label = host_supported()
        if not ok_host:
            return EngineAvailability(installed=False, reason=host_label)
        if not venv_ready():
            return EngineAvailability(
                installed=False,
                reason=(
                    "LiteRT-LM is not installed yet. Run `hermes litert install` "
                    "(NVIDIA RTX 30+, Linux x86_64 or Windows x64)."
                ),
            )
        probe = _probe_snapshot()
        if probe is None or not probe.ok:
            return EngineAvailability(
                installed=False,
                reason=(probe.reason if probe is not None else "NVIDIA GPU probe failed"),
            )
        return EngineAvailability(installed=True, version=_installed_version())

    def status(self) -> EngineStatus:
        from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint

        endpoint = resolve_litert_endpoint()
        running = endpoint is not None
        return EngineStatus(
            server_running=running,
            stopped=not _enabled(),
            detail=(endpoint.served_model_name or None) if endpoint is not None else None,
        )

    def list_models(self) -> list[EngineModel]:
        from hermes_cli.litert_runtime.catalog import catalog_models, staged_model_ids
        from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint

        staged = set(staged_model_ids())
        if not staged:
            return []
        endpoint = resolve_litert_endpoint()
        enabled = _enabled()
        out: list[EngineModel] = []
        for row in catalog_models():
            mid = str(row["id"])
            if mid not in staged:
                continue
            if endpoint is not None:
                state = "loaded" if endpoint.served_model_name == mid else "unloaded"
            else:
                state = "not_running" if enabled else "stopped"
            out.append(_model_from_row(row, state))
        return out

    def _make_room(self, model_id: str) -> None:
        """Ask the seam's GPU-share to eject other engines' loaded models for this one."""
        if not SEAM_PRESENT:
            return
        try:
            from agent.local_engine_gpu import make_room  # type: ignore[import-not-found]
            from hermes_cli.litert_runtime.catalog import entry_for

            entry = entry_for(model_id) or {}
            need_mib = math.ceil(float(entry.get("gpu_gb") or 0) * 1024 * _VRAM_HEADROOM)
            if need_mib > 0:
                make_room(ENGINE_NAME, need_mib)
        except Exception:  # health: allow BLE001 -- freeing GPU memory is best effort; the turn goes on
            logger.warning("LiteRT-LM could not make GPU room for %s", model_id, exc_info=True)

    def ensure_ready(self, model_id: str, budget_s: float) -> EngineEndpoint:
        from hermes_cli.litert_runtime.catalog import entry_for, staged_model_ids
        from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint
        from hermes_cli.litert_runtime.probe import probe_nvidia
        from hermes_cli.litert_runtime.supervisor import ensure_started

        mid = (model_id or "").strip()
        entry = entry_for(mid)
        if entry is None or entry.get("id") != mid:
            raise EngineUnavailable(f"Unknown LiteRT-LM model {model_id!r}.")
        probe = probe_nvidia()
        if not probe.ok:
            raise EngineUnavailable(probe.reason)
        endpoint = resolve_litert_endpoint()
        if endpoint is not None and endpoint.served_model_name == mid:
            return EngineEndpoint(endpoint.base_url, endpoint.api_key or "")
        if mid not in staged_model_ids():
            raise EngineUnavailable(
                f"{entry.get('name') or mid} isn't downloaded yet. Add it from Local Models or run "
                f"`hermes litert import --model {mid}` ({entry.get('disk_gb', '?')} GB)."
            )
        self._make_room(mid)
        wait_s = max(5.0, min(float(budget_s or 0) or 180.0, 180.0))
        try:
            ensure_started(mid, timeout_s=wait_s, stop_other_engines=not SEAM_PRESENT)
        except Exception as exc:
            raise EngineUnavailable(f"LiteRT-LM could not start {mid}: {exc}") from exc
        endpoint = resolve_litert_endpoint()
        if endpoint is None or endpoint.served_model_name != mid:
            raise EngineUnavailable(f"LiteRT-LM did not come up serving {mid}.")
        return EngineEndpoint(endpoint.base_url, endpoint.api_key or "")

    def load(self, model_id: str) -> str:
        """Start the server if needed, then force the model resident with a 1-token prompt.

        ``litert-lm serve`` loads a model lazily on its first request; there is no load endpoint.
        """
        endpoint = self.ensure_ready(model_id, 180.0)
        payload = json.dumps({
            "model": model_id,
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 1,
        }).encode()
        headers = {"Content-Type": "application/json"}
        if endpoint.api_key:
            headers["Authorization"] = f"Bearer {endpoint.api_key}"
        request = urllib.request.Request(
            endpoint.base_url.rstrip("/") + "/chat/completions", data=payload, headers=headers,
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                response.read()
        except (urllib.error.URLError, OSError, TimeoutError, ValueError) as exc:
            raise EngineUnavailable(f"LiteRT-LM failed to load {model_id}: {exc}") from exc
        return f"Loaded {model_id}"

    def eject(self, model_id: str) -> str:
        from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint

        endpoint = resolve_litert_endpoint()
        if endpoint is None:
            return f"{model_id} is not loaded (LiteRT-LM server is not running)"
        served = endpoint.served_model_name or ""
        if served and served != model_id:
            return f"{model_id} is not loaded (LiteRT-LM is serving {served})"
        from hermes_cli.local_engines import stop_litert_engine

        stop_litert_engine()
        return f"Ejected {model_id}"

    def _default_model_id(self, staged: list[str]) -> str:
        """The configured LiteRT selection when it is staged (``litert:<id>`` or bare), else first."""
        try:
            from hermes_cli.config import load_config_readonly

            model = (load_config_readonly() or {}).get("model") or {}
            default = str(model.get("default") or "").strip()
            if default.startswith(f"{ENGINE_NAME}:"):
                default = default.split(":", 1)[1]
            if default in staged:
                return default
        except Exception:
            pass
        return staged[0]

    def start(self) -> str:
        from hermes_cli.litert_runtime.catalog import staged_model_ids
        from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint
        from hermes_cli.litert_runtime.probe import probe_nvidia
        from hermes_cli.litert_runtime.supervisor import ensure_started

        endpoint = resolve_litert_endpoint()
        if endpoint is not None:
            return f"LiteRT-LM is already running at {endpoint.base_url}"
        probe = probe_nvidia()
        if not probe.ok:
            raise EngineUnavailable(probe.reason)
        staged = staged_model_ids()
        if not staged:
            raise EngineUnavailable(
                "No LiteRT-LM model is imported. Add one from Local Models or run "
                "`hermes litert import`."
            )
        primary = self._default_model_id(staged)
        self._make_room(primary)
        _set_enabled(True)
        try:
            sup = ensure_started(primary, stop_other_engines=not SEAM_PRESENT)
        except Exception as exc:
            raise EngineUnavailable(f"LiteRT-LM could not start: {exc}") from exc
        return f"LiteRT-LM server started at {sup.base_url}"

    def stop(self) -> str:
        from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint

        if resolve_litert_endpoint() is not None or _enabled():
            try:
                from hermes_cli.local_engines import stop_litert_engine

                stop_litert_engine()
            except Exception as exc:
                raise EngineUnavailable(f"LiteRT-LM could not stop: {exc}") from exc
        _set_enabled(False)
        return "LiteRT-LM server stopped"

    def current_endpoint(self) -> EngineEndpoint | None:
        from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint

        endpoint = resolve_litert_endpoint()
        if endpoint is None:
            return None
        return EngineEndpoint(endpoint.base_url, endpoint.api_key or "")

    def capabilities(self, model_id: str) -> dict[str, Any]:
        del model_id
        return {"vision": True, "context_length": CONTEXT_LENGTH}

    def add_model_form(self) -> EngineForm | None:
        from hermes_cli.litert_runtime.catalog import catalog_models, staged_model_ids

        staged = set(staged_model_ids())
        missing = [str(row["id"]) for row in catalog_models() if str(row["id"]) not in staged]
        if not missing:
            return None
        return EngineForm(
            title="Import a Qwen4 LiteRT-LM model",
            fields=(
                EngineField(
                    key="model", label="Model", type="choice", required=True,
                    choices=tuple(missing),
                    help="Downloaded from litert-community/Qwen4-35B-A3B into the LiteRT store.",
                ),
            ),
            submit_label="Import",
        )

    def add_model(self, values: dict[str, Any]) -> EngineModel:
        from hermes_cli.litert_runtime.catalog import entry_for
        from hermes_cli.litert_runtime.probe import probe_nvidia
        from hermes_cli.litert_runtime.supervisor import import_model

        mid = str((values or {}).get("model") or (values or {}).get("id") or "").strip()
        entry = entry_for(mid)
        if entry is None or entry.get("id") != mid:
            raise EngineUnavailable(f"Unknown LiteRT-LM model {mid!r}.")
        probe = probe_nvidia()
        if not probe.ok:
            raise EngineUnavailable(probe.reason)
        try:
            import_model(mid)
        except Exception as exc:
            raise EngineUnavailable(f"LiteRT-LM import failed for {mid}: {exc}") from exc
        state = "not_running" if _enabled() else "stopped"
        return _model_from_row(entry, state)

    def remove_model(self, model_id: str) -> str:
        from hermes_cli.litert_runtime.catalog import entry_for, model_file
        from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint
        from hermes_cli.litert_runtime.paths import litert_lm_executable

        mid = (model_id or "").strip()
        entry = entry_for(mid)
        if entry is None or entry.get("id") != mid:
            raise EngineUnavailable(f"Unknown LiteRT-LM model {model_id!r}.")
        endpoint = resolve_litert_endpoint()
        if endpoint is not None and endpoint.served_model_name == mid:
            raise EngineBusy(f"LiteRT-LM is serving {mid}; stop the server before removing it.")
        exe = litert_lm_executable()
        if exe.is_file():
            try:
                subprocess.run(
                    [str(exe), "delete", mid], input="y\n", capture_output=True, text=True,
                    timeout=120, check=False,
                )
            except (OSError, subprocess.TimeoutExpired) as exc:
                logger.warning("litert-lm delete %s failed: %s", mid, exc)
        model_file(mid).unlink(missing_ok=True)
        return f"Removed {mid}"


_SINGLETON: LitertLocalEngine | None = None


def litert_local_engine() -> LitertLocalEngine:
    global _SINGLETON
    if _SINGLETON is None:
        _SINGLETON = LitertLocalEngine()
    return _SINGLETON


def register(ctx: Any) -> LitertLocalEngine:
    """Plugin-context registration: ``ctx.register_local_engine(engine)`` on the seam build."""
    registerer = getattr(ctx, "register_local_engine", None)
    if registerer is None:
        raise EngineUnavailable(
            "This Hermes build has no pluggable local-engine seam (agent.local_engine)."
        )
    engine = LitertLocalEngine()
    registerer(engine)
    return engine


def register_in_tree() -> bool:
    """Register ``litert`` with ``agent.local_engine_registry`` when the seam is present."""
    if not SEAM_PRESENT:
        return False
    try:
        import importlib

        reg = importlib.import_module("agent.local_engine_registry")

        if reg.get_provider(ENGINE_NAME) is not None:
            return True
        reg.register_provider(litert_local_engine())
        return True
    except Exception:  # health: allow BLE001 -- registration is best effort on unknown builds
        logger.warning("could not register LiteRT-LM as a local engine", exc_info=True)
        return False
