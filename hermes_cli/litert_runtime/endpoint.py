"""OpenAI-compatible endpoint for the managed LiteRT-LM server."""

from __future__ import annotations

from dataclasses import dataclass
import logging

from hermes_cli.litert_runtime.paths import default_base_url, listen_port
from hermes_cli.litert_runtime.supervisor import read_state

logger = logging.getLogger(__name__)

LITERT_PROVIDER_ID = "litert"
LITERT_ALIASES = (LITERT_PROVIDER_ID, "litert-lm", "litertlm")


@dataclass(frozen=True)
class LitertEndpoint:
    base_url: str
    api_key: str
    served_model_name: str
    pid: int
    port: int


def resolve_litert_endpoint(config: dict | None = None) -> LitertEndpoint | None:
    """Return the live LiteRT endpoint, or None when the server is down."""
    state = read_state()
    if not state:
        return None
    port = int(state.get("port") or listen_port(config))
    return LitertEndpoint(
        base_url=str(state.get("base_url") or default_base_url(port)),
        api_key=str(state.get("api_key") or "no-key-required"),
        served_model_name=str(state.get("served_model_name") or ""),
        pid=int(state.get("pid") or 0),
        port=port,
    )
