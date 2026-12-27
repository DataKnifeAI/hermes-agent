"""Persist LiteRT as the selected Hermes provider without pinning context."""

from __future__ import annotations

from hermes_cli.litert_runtime.endpoint import LITERT_PROVIDER_ID
from hermes_cli.litert_runtime.paths import default_base_url, listen_host, listen_port


def persist_litert_selection(model_id: str, config: dict | None = None) -> dict:
    """Write provider + model + base_url. Drop ``model.context_length``.

    The 64k tool-loop floor lives in ``agent.model_metadata.MINIMUM_CONTEXT_LENGTH``.
    Pinning a smaller window here would clip the LiteRT native context.
    """
    from hermes_cli.config import load_config
    from hermes_cli.model_setup_flows_common import _persist_model

    cfg = config if config is not None else load_config()

    def finish(saved_cfg: dict, model: dict) -> None:
        model.pop("context_length", None)
        lr = dict(saved_cfg.get("local_runtime") or {}) if isinstance(saved_cfg.get("local_runtime"), dict) else {}
        litert = dict(lr.get("litert") or {}) if isinstance(lr.get("litert"), dict) else {}
        litert["enabled"] = True
        lr["litert"] = litert
        saved_cfg["local_runtime"] = lr

    return _persist_model(
        model_id, LITERT_PROVIDER_ID,
        base_url=default_base_url(listen_port(cfg), listen_host(cfg)),
        finish=finish,
    )
