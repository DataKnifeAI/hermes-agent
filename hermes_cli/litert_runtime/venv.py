"""Isolated venv for managed LiteRT-LM.

Hermes creates this venv — the user does not pip-install into the Hermes
interpreter, does not install the CUDA Toolkit, and does not build LiteRT.
Python 3.11–3.13; uv fetches 3.12 when the host is 3.14.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path

from hermes_cli.litert_runtime.paths import (
    PACKAGES, install_log_path, litert_lm_executable, runtimes_root, venv_dir, venv_python,
)

logger = logging.getLogger(__name__)

_PY_MIN = (3, 11)
_PY_MAX = (3, 14)  # exclusive


def venv_ready() -> bool:
    return litert_lm_executable().is_file()


def missing_engine_hint() -> str | None:
    """Actionable text when the isolated LiteRT venv is missing; ``None`` when it is installed.

    Mirrors ``local_runtime.binaries.missing_engine_hint``: only diagnose a missing engine
    after the caller has ruled out a serving endpoint.
    """
    if venv_ready():
        return None
    return (
        "The LiteRT-LM server isn't running because the LiteRT-LM engine isn't installed. "
        "Run `hermes litert install` (or `hermes model` → Local NVIDIA (LiteRT-LM)) to set it up. "
        "You can also switch models with /model."
    )


def _py_pair(text: str) -> tuple[int, int] | None:
    bits = (text or "").strip().split(".")
    if len(bits) < 2 or not bits[0].isdigit() or not bits[1].isdigit():
        return None
    return int(bits[0]), int(bits[1])


def _py_supported(pair: tuple[int, int] | None) -> bool:
    return pair is not None and _PY_MIN <= pair < _PY_MAX


def resolve_venv_python(pin: str | None = "") -> str:
    pin = (pin or "").strip()
    if pin:
        as_path = Path(pin).expanduser()
        if as_path.is_file():
            return str(as_path)
        found = shutil.which(pin) or shutil.which(f"python{pin}")
        if found:
            return found
        if pin[0].isdigit() and shutil.which("uv"):
            return pin
        raise RuntimeError(f"need CPython {pin} for the LiteRT venv")
    running = (sys.version_info[0], sys.version_info[1])
    if _py_supported(running):
        return str(Path(sys.executable))
    for minor in (13, 12, 11):
        found = shutil.which(f"python3.{minor}")
        if found:
            return found
    if shutil.which("uv"):
        return "3.12"
    raise RuntimeError(
        "LiteRT-LM needs CPython >=3.11,<3.14. Install Python 3.12 or uv "
        f"(which can fetch 3.12). Running {running[0]}.{running[1]}"
    )


def _assert_isolated(target: Path) -> None:
    resolved = target.resolve()
    hermes = Path(sys.prefix).resolve()
    try:
        resolved.relative_to(hermes)
    except ValueError:
        return
    raise RuntimeError(
        f"refusing to install LiteRT into the Hermes venv ({hermes}); "
        "the managed engine uses an isolated runtimes/litert/.venv"
    )


def _uv_install_env() -> dict[str, str]:
    env = os.environ.copy()
    env["UV_NO_CONFIG"] = "1"
    return env


def _stream(cmd: list[str], log_path: Path, *, cwd: Path | None = None,
            env: dict[str, str] | None = None) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("LiteRT install: %s", " ".join(cmd))
    with log_path.open("ab") as log:
        log.write(f"+ {' '.join(cmd)}\n".encode())
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=cwd, env=env)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed rc={proc.returncode}: {' '.join(cmd)} (log: {log_path})"
        )


def install_venv(*, python: str | None = "") -> Path:
    """Create ``runtimes/litert/.venv`` and pip-install the NVIDIA nightly wheels."""
    root = runtimes_root()
    root.mkdir(parents=True, exist_ok=True)
    target = venv_dir()
    _assert_isolated(target)
    log = install_log_path()
    spec = resolve_venv_python(python)
    uv = shutil.which("uv")
    env = _uv_install_env()
    if uv:
        cmd = [uv, "venv", "--python", spec, str(target)]
        if not target.exists():
            _stream(cmd, log, cwd=root, env=env)
        py = venv_python()
        _assert_isolated(py)
        _stream(
            [uv, "pip", "install", "--python", str(py), "--upgrade", *PACKAGES],
            log, cwd=root, env=env,
        )
    else:
        if not target.exists():
            _stream([sys.executable, "-m", "venv", str(target)], log, cwd=root, env=env)
        py = venv_python()
        _assert_isolated(py)
        _stream([str(py), "-m", "pip", "install", "--upgrade", "pip"], log, cwd=root, env=env)
        _stream([str(py), "-m", "pip", "install", "--upgrade", *PACKAGES], log, cwd=root, env=env)
    exe = litert_lm_executable()
    if not exe.is_file():
        raise RuntimeError(f"LiteRT install finished but {exe} is missing (log: {log})")
    return exe
