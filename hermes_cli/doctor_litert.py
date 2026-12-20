"""``hermes doctor`` rows for the managed LiteRT-LM engine (NVIDIA RTX 30+).

Never starts serve, never writes ``~/.hermes``. CPU LiteRT is a later PR.
"""

from __future__ import annotations

from hermes_cli.doctor_report import Finding, check_bool, check_info, check_ok, check_warn, doctor_check


def _litert_enabled(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    lr = cfg.get("local_runtime")
    if not isinstance(lr, dict):
        return False
    litert = lr.get("litert")
    return isinstance(litert, dict) and bool(litert.get("enabled"))


@doctor_check(on_error="LiteRT runtime")
def _check_litert_runtime(should_fix: bool, f: Finding) -> None:
    """Probe GPU / venv / staged weights / live serve. Opt-in: no GPU is info, not a fail."""
    del should_fix
    from hermes_cli.config import load_config
    from hermes_cli.litert_runtime.catalog import recommend_model, staged_model_ids
    from hermes_cli.litert_runtime.endpoint import resolve_litert_endpoint
    from hermes_cli.litert_runtime.probe import probe_nvidia
    from hermes_cli.litert_runtime.venv import venv_ready

    probe = probe_nvidia()
    if not probe.ok:
        check_info(f"LiteRT-LM skipped ({probe.reason})")
        return
    check_ok("LiteRT GPU", f"{probe.name} ({probe.vram_gb:.1f} GiB, cap {probe.compute_cap})")
    rec = recommend_model(probe.vram_gb)
    if rec:
        check_info(f"catalog recommend {rec['id']}")
    check_bool(
        venv_ready(),
        ("LiteRT venv", "(isolated runtimes/litert/.venv)"),
        ("LiteRT venv", "(run hermes litert install)"),
    )
    staged = staged_model_ids()
    if staged:
        check_ok("LiteRT models", ", ".join(staged))
    else:
        check_info("no .litertlm imported yet (hermes litert import)")
    endpoint = resolve_litert_endpoint()
    enabled = _litert_enabled(load_config())
    if endpoint is not None:
        check_ok(
            "LiteRT serve",
            f"{endpoint.base_url} {endpoint.served_model_name} pid={endpoint.pid}",
        )
        return
    if enabled:
        check_warn("LiteRT serve", "(enabled but not running — hermes litert start)")
        f.manual_issues.append(
            "LiteRT is enabled but litert-lm serve is down. Run `hermes litert start`."
        )
        return
    check_info("LiteRT serve not running")
