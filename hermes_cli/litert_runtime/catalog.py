"""Qwen4 LiteRT-LM catalog and on-disk staging."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from hermes_cli.litert_runtime.paths import installed_model_path, models_dir

_CATALOG = Path(__file__).with_name("catalog.json")


@lru_cache(maxsize=1)
def catalog_models() -> tuple[dict[str, Any], ...]:
    data = json.loads(_CATALOG.read_text(encoding="utf-8"))
    models = data.get("models") or []
    return tuple(dict(row) for row in models if isinstance(row, dict) and row.get("id"))


def entry_for(model_id: str) -> dict[str, Any] | None:
    want = (model_id or "").strip()
    for row in catalog_models():
        if row["id"] == want or row.get("filename") == want:
            return dict(row)
    return None


def recommend_model(vram_gb: float) -> dict[str, Any] | None:
    """Pick the highest-quality Qwen4 file that fits *vram_gb*.

    Q4 is the 24 GB published path (a 4090 reports ~24564 MiB ≈ 23.99 GiB).
    Q3 is the safer 16 GB default.
    """
    if vram_gb >= 23.5:
        return entry_for("qwen4-35b-a3b-q4")
    if vram_gb >= 16:
        return entry_for("qwen4-35b-a3b-q3")
    if vram_gb >= 12:
        return entry_for("qwen4-35b-a3b-q2")
    return None


def model_file(model_id: str) -> Path:
    entry = entry_for(model_id)
    name = (entry or {}).get("filename") or f"{model_id}.litertlm"
    return models_dir() / name


def staged_model_ids() -> list[str]:
    """Catalog ids whose ``.litertlm`` is on disk: Hermes marker or CLI's own store."""
    root = models_dir()
    present = (
        {p.name for p in root.iterdir() if p.is_file() and p.suffix == ".litertlm"}
        if root.is_dir()
        else set()
    )
    staged: list[str] = []
    for row in catalog_models():
        if row.get("filename") in present or installed_model_path(str(row["id"])).is_file():
            staged.append(row["id"])
    return staged


def huggingface_import_argv(exe: Path, entry: dict[str, Any]) -> list[str]:
    return [
        str(exe),
        "import",
        f"--from-huggingface-repo={entry['repo']}",
        str(entry["filename"]),
        str(entry["id"]),
    ]
