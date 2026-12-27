"""``hermes model`` → Local NVIDIA (LiteRT-LM).

llama.cpp stays the beginner Local models path. This flow is the NVIDIA RTX 30+
fast path: probe, isolated venv, one ``.litertlm``, serve on 18437.
``model.context_length`` is left unset so the 64k tool-loop floor stays live.
"""

from __future__ import annotations

from hermes_cli.litert_runtime.catalog import catalog_models, recommend_model, staged_model_ids
from hermes_cli.litert_runtime.probe import probe_nvidia


def litert_available() -> bool:
    """True only when this machine has an RTX 30+ NVIDIA GPU. CPU LiteRT is a later PR."""
    return probe_nvidia().ok


def _model_flow_litert(config, current_model=""):
    del config
    from hermes_cli.litert_runtime.activate import persist_litert_selection
    from hermes_cli.litert_runtime.supervisor import ensure_started, import_model
    from hermes_cli.litert_runtime.venv import install_venv, venv_ready
    from hermes_cli.main_provider_setup import _prompt_provider_choice
    from hermes_cli.setup import prompt_yes_no

    probe = probe_nvidia()
    if not probe.ok:
        print(f"  {probe.reason}")
        print("  Stay on Local models (llama.cpp) for AMD, Intel, CPU, and older NVIDIA.")
        return
    rec = recommend_model(probe.vram_gb)
    staged = set(staged_model_ids())
    rows = list(catalog_models())
    labels = []
    for row in rows:
        star = "★ " if rec and row["id"] == rec["id"] else "  "
        have = " downloaded" if row["id"] in staged else ""
        current = "  ← currently active" if current_model == row["id"] else ""
        labels.append(
            f"{star}{row['name']} (min {row['min_vram_gb']} GiB, {row['disk_gb']} GB disk){have}{current}"
        )
    labels.append("Cancel")
    default = next((i for i, r in enumerate(rows) if rec and r["id"] == rec["id"]), 0)
    idx = _prompt_provider_choice(
        labels, default=default,
        title=f"LiteRT-LM on {probe.name} ({probe.vram_gb:.1f} GiB) — Qwen4 .litertlm:",
    )
    if idx is None or idx >= len(rows):
        print("No change.")
        return
    entry = rows[idx]
    # Recovery bypasses the dashboard's write check and can install an engine before activation.
    from hermes_cli.config import is_managed, managed_error

    if is_managed():
        managed_error("activate a local model")
        return
    if not venv_ready():
        if not prompt_yes_no(
            "  Install LiteRT-LM into an isolated venv (pip nightly wheels, no CUDA Toolkit)?",
            True,
        ):
            print("No change.")
            return
        print("  Installing LiteRT-LM (this can take a few minutes)…")
        install_venv()
    if entry["id"] not in staged:
        if not prompt_yes_no(f"  Download {entry['filename']} from Hugging Face?", True):
            print("No change.")
            return
        print(f"  Importing {entry['id']}…")
        import_model(entry["id"])
    print("  Starting litert-lm serve (TensorRT-RTX backend `npu`, set in config.json)…")
    sup = ensure_started(entry["id"])
    persist_litert_selection(entry["id"])
    print(f"  Serving at {sup.base_url} (pid {sup.pid or '?'})")
    print(f"Default model set to: {entry['name']} (via LiteRT-LM)")
    print("model.context_length left unset (64k tool-loop floor).")
