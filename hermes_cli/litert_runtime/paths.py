"""Filesystem layout for the managed LiteRT-LM engine.

Wheels live under the default Hermes root (machine-scoped, shared across
profiles). Logs join the profile log dir. Bind 18437 — llama.cpp is 18434,
GPU/CPU vLLM (optional sibling) keep 18435/18436. Never 8000/8080.

``litert-lm`` keeps its own model store under ``$HOME/.litert-lm/models`` and
ignores ``LITERT_LM_HOME`` (import writes ``<id>/model.litertlm`` there and
serve loads it from there), so staged/import checks look at both places.
"""

from __future__ import annotations

import os
from pathlib import Path

LISTEN_PORT = 18437
LLAMA_CPP_PORT = 18434
RESERVED_PORTS = (18434, 18435, 18436, 18437)
PACKAGES = ("litert-lm-nightly", "ai-edge-litert-sdk-nvidia-nightly")
NVIDIA_BACKEND = "npu"
LOOPBACK = "127.0.0.1"


def runtimes_root() -> Path:
    from hermes_constants import get_default_hermes_root

    return get_default_hermes_root() / "runtimes" / "litert"


def venv_dir() -> Path:
    return runtimes_root() / ".venv"


def venv_python() -> Path:
    if os.name == "nt":
        return venv_dir() / "Scripts" / "python.exe"
    return venv_dir() / "bin" / "python"


def litert_lm_executable() -> Path:
    if os.name == "nt":
        return venv_dir() / "Scripts" / "litert-lm.exe"
    return venv_dir() / "bin" / "litert-lm"


def litert_lm_home() -> Path:
    """Where the ``litert-lm`` CLI itself keeps models/cache (``$HOME/.litert-lm``)."""
    return Path.home() / ".litert-lm"


def installed_model_path(model_id: str) -> Path:
    """The copy ``litert-lm import``/``serve`` use for *model_id* (CLI-owned store)."""
    return litert_lm_home() / "models" / model_id / "model.litertlm"


def models_dir() -> Path:
    """Hermes-side staging markers (symlinks pointing at the CLI's model file)."""
    return runtimes_root() / "models"


def serve_config_path() -> Path:
    return runtimes_root() / "config.json"


def state_path() -> Path:
    return runtimes_root() / "server.json"


def last_error_path() -> Path:
    return runtimes_root() / "last_error.json"


def hermes_logs_dir() -> Path:
    from hermes_constants import get_hermes_home

    return get_hermes_home() / "logs"


def server_log_path() -> Path:
    return hermes_logs_dir() / "litert-server.log"


def install_log_path() -> Path:
    return hermes_logs_dir() / "litert-install.log"


def default_base_url(port: int = LISTEN_PORT, host: str = LOOPBACK) -> str:
    return f"http://{host or LOOPBACK}:{int(port)}/v1"


def listen_port(config: dict | None = None) -> int:
    raw = ((config or {}).get("local_runtime") or {}).get("litert") or {}
    try:
        port = int(raw.get("port") or 0)
    except (TypeError, ValueError):
        port = 0
    return port if port > 0 else LISTEN_PORT


def listen_host(config: dict | None = None) -> str:
    raw = ((config or {}).get("local_runtime") or {}).get("litert") or {}
    host = str(raw.get("host") or LOOPBACK).strip() or LOOPBACK
    return host
