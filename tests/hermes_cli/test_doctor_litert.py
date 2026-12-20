"""Doctor reports LiteRT without starting serve or writing ~/.hermes."""

from __future__ import annotations

from hermes_cli.doctor_report import Finding
from hermes_cli.litert_runtime.endpoint import LitertEndpoint
from hermes_cli.litert_runtime.probe import Probe


def _run(monkeypatch, *, probe, venv, staged, endpoint, cfg) -> tuple[Finding, str]:
    from hermes_cli.doctor_litert import _check_litert_runtime

    monkeypatch.setattr("hermes_cli.litert_runtime.probe.probe_nvidia", lambda: probe)
    monkeypatch.setattr("hermes_cli.litert_runtime.venv.venv_ready", lambda: venv)
    monkeypatch.setattr("hermes_cli.litert_runtime.catalog.staged_model_ids", lambda: staged)
    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint", lambda: endpoint)
    monkeypatch.setattr("hermes_cli.config.load_config", lambda: cfg)
    finding = _check_litert_runtime(False)
    return finding, ""


def test_doctor_skips_without_rtx(monkeypatch, capsys):
    finding, _ = _run(
        monkeypatch,
        probe=Probe(ok=False, reason="no NVIDIA GPU"),
        venv=False, staged=[], endpoint=None, cfg={},
    )
    out = capsys.readouterr().out
    assert finding.manual_issues == []
    assert finding.issues == []
    assert "LiteRT-LM skipped" in out


def test_doctor_reports_live_serve(monkeypatch, capsys):
    ep = LitertEndpoint(
        base_url="http://127.0.0.1:18437/v1",
        api_key="no-key-required",
        served_model_name="qwen4-35b-a3b-q4",
        pid=42,
        port=18437,
    )
    finding, _ = _run(
        monkeypatch,
        probe=Probe(ok=True, reason="", name="NVIDIA GeForce RTX 4090", vram_mib=24564, compute_cap="8.9"),
        venv=True, staged=["qwen4-35b-a3b-q4"], endpoint=ep,
        cfg={"local_runtime": {"litert": {"enabled": True}}},
    )
    out = capsys.readouterr().out
    assert finding.manual_issues == []
    assert "RTX 4090" in out
    assert "qwen4-35b-a3b-q4" in out
    assert "18437" in out


def test_doctor_warns_when_enabled_but_down(monkeypatch, capsys):
    finding, _ = _run(
        monkeypatch,
        probe=Probe(ok=True, reason="", name="NVIDIA GeForce RTX 4090", vram_mib=24564, compute_cap="8.9"),
        venv=True, staged=["qwen4-35b-a3b-q4"], endpoint=None,
        cfg={"local_runtime": {"litert": {"enabled": True}}},
    )
    out = capsys.readouterr().out
    assert any("litert start" in i for i in finding.manual_issues)
    assert "enabled but not running" in out


def test_doctor_no_issue_when_gpu_idle(monkeypatch, capsys):
    finding, _ = _run(
        monkeypatch,
        probe=Probe(ok=True, reason="", name="NVIDIA GeForce RTX 4090", vram_mib=24564, compute_cap="8.9"),
        venv=False, staged=[], endpoint=None, cfg={},
    )
    out = capsys.readouterr().out
    assert finding.manual_issues == []
    assert finding.issues == []
    assert "not running" in out


def test_doctor_checks_include_litert():
    from hermes_cli.doctor import DOCTOR_CHECKS
    from hermes_cli.doctor_litert import _check_litert_runtime

    assert any(fn is _check_litert_runtime for _title, fn in DOCTOR_CHECKS)
