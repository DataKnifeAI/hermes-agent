"""``hermes litert`` command implementations."""

from __future__ import annotations

import json
import sys

from hermes_cli.litert_runtime.catalog import catalog_models, recommend_model, staged_model_ids
from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint
from hermes_cli.litert_runtime.paths import PACKAGES, listen_port, litert_lm_executable
from hermes_cli.litert_runtime.probe import probe_nvidia
from hermes_cli.litert_runtime.venv import install_venv, venv_ready


def _print(msg: str) -> None:
    print(msg, flush=True)


def _pick_model(args) -> str:
    mid = (getattr(args, "model", "") or "").strip()
    if mid:
        return mid
    probe = probe_nvidia()
    rec = recommend_model(probe.vram_gb) if probe.ok else None
    if rec:
        return rec["id"]
    raise RuntimeError(
        "pass --model or run on an RTX 30+ GPU so a catalog row can be recommended"
    )


def cmd_status(_args) -> int:
    probe = probe_nvidia()
    rec = recommend_model(probe.vram_gb) if probe.ok else None
    port = listen_port()
    try:
        from hermes_cli.config import load_config

        port = listen_port(load_config())
    except Exception:
        pass
    endpoint = resolve_litert_endpoint()
    payload = {
        "probe": {
            "ok": probe.ok, "reason": probe.reason, "name": probe.name,
            "vram_gb": round(probe.vram_gb, 1), "compute_cap": probe.compute_cap,
            "platform": probe.platform,
        },
        "venv_ready": venv_ready(),
        "litert_lm": str(litert_lm_executable()) if venv_ready() else "",
        "packages": list(PACKAGES),
        "recommend": rec["id"] if rec else "",
        "staged": staged_model_ids(),
        "endpoint": None if endpoint is None else {
            "base_url": endpoint.base_url, "model": endpoint.served_model_name, "pid": endpoint.pid,
        },
        "port": port,
    }
    _print(json.dumps(payload, indent=2))
    if not probe.ok:
        _print(probe.reason)
        return 2
    return 0


def cmd_install(args) -> int:
    probe = probe_nvidia()
    if not probe.ok:
        _print(probe.reason)
        return 2
    exe = install_venv(python=getattr(args, "python", "") or "")
    _print(f"LiteRT venv ready: {exe}")
    return 0


def cmd_recommend(_args) -> int:
    probe = probe_nvidia()
    if not probe.ok:
        _print(probe.reason)
        return 2
    rec = recommend_model(probe.vram_gb)
    staged = set(staged_model_ids())
    for row in catalog_models():
        star = " *" if rec and row["id"] == rec["id"] else ""
        have = " staged" if row["id"] in staged else ""
        _print(
            f"{row['id']}{star}{have}  {row['name']}  "
            f"min {row['min_vram_gb']} GiB  file {row['filename']}"
        )
    if rec:
        _print(f"recommend: {rec['id']} for {probe.name} ({probe.vram_gb:.1f} GiB)")
    return 0


def cmd_import(args) -> int:
    from hermes_cli.litert_runtime.supervisor import import_model

    probe = probe_nvidia()
    if not probe.ok:
        _print(probe.reason)
        return 2
    mid = _pick_model(args)
    dest = import_model(mid, python=getattr(args, "python", "") or "")
    _print(f"imported {mid} → {dest}")
    return 0


def cmd_start(args) -> int:
    from hermes_cli.litert_runtime.supervisor import ensure_started, import_model

    probe = probe_nvidia()
    if not probe.ok:
        _print(probe.reason)
        return 2
    mid = _pick_model(args)
    import_model(mid, python=getattr(args, "python", "") or "")
    sup = ensure_started(mid)
    _print(f"serving {mid} at {sup.base_url} pid={sup.pid or '?'}")
    return 0


def cmd_use(args) -> int:
    from hermes_cli.litert_runtime.activate import persist_litert_selection
    from hermes_cli.litert_runtime.supervisor import ensure_started, import_model

    probe = probe_nvidia()
    if not probe.ok:
        _print(probe.reason)
        return 2
    mid = _pick_model(args)
    import_model(mid, python=getattr(args, "python", "") or "")
    sup = ensure_started(mid)
    persist_litert_selection(mid)
    _print(f"using {mid} at {sup.base_url}")
    _print("model.context_length left unset (64k tool-loop floor).")
    return 0


def cmd_stop(_args) -> int:
    from hermes_cli.local_engines import stop_litert_engine

    stop_litert_engine()
    _print("LiteRT server stopped")
    return 0


_HANDLERS = {
    "status": cmd_status,
    "install": cmd_install,
    "recommend": cmd_recommend,
    "import": cmd_import,
    "start": cmd_start,
    "use": cmd_use,
    "stop": cmd_stop,
}


def cmd_litert(args) -> int:
    action = getattr(args, "litert_cmd", None)
    handler = _HANDLERS.get(action)
    if handler is None:
        print("usage: hermes litert {status,install,recommend,import,start,use,stop}", file=sys.stderr)
        return 2
    try:
        return int(handler(args))
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
