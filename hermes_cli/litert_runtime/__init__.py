"""Managed LiteRT-LM sibling engine (NVIDIA RTX 30+ fast path).

llama.cpp stays the beginner default. This package installs an isolated pip
venv (``litert-lm-nightly`` + ``ai-edge-litert-sdk-nvidia-nightly``), imports
one ``.litertlm`` file, and serves OpenAI-compatible HTTP on a private port.
Do not set ``model.context_length`` — the 64k tool-loop floor stays live.
"""

from __future__ import annotations

from hermes_cli.litert_runtime.catalog import catalog_models, recommend_model, staged_model_ids
from hermes_cli.litert_runtime.endpoint import LITERT_ALIASES, LITERT_PROVIDER_ID, resolve_litert_endpoint
from hermes_cli.litert_runtime.probe import Probe, probe_nvidia

__all__ = [
    "LITERT_ALIASES",
    "LITERT_PROVIDER_ID",
    "Probe",
    "catalog_models",
    "probe_nvidia",
    "recommend_model",
    "resolve_litert_endpoint",
    "staged_model_ids",
]
