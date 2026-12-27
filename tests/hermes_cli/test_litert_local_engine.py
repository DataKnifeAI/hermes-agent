"""Contracts for LiteRT-LM as a pluggable LocalEngine (upstream engine seam).

The adapter is exercised against the seam's value types directly (this base has no
``agent.local_engine`` module, so ``engine.py`` binds structural mirrors); seam-only
behaviour (in-tree registration, ``make_room``, legacy row suppression) is tested via
monkeypatched seam state.
"""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from hermes_cli.litert_runtime import engine as eng
from hermes_cli.litert_runtime.endpoint import LitertEndpoint
from hermes_cli.litert_runtime.probe import Probe

_OK_PROBE = Probe(ok=True, reason="", name="NVIDIA GeForce RTX 4090", vram_mib=24564,
                  compute_cap="8.9", platform="linux-x86_64")


@pytest.fixture
def hermes_root(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    home = tmp_path / ".hermes"
    home.mkdir()
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: home)
    litert_home = tmp_path / ".litert-lm"
    monkeypatch.setattr("hermes_cli.litert_runtime.paths.litert_lm_home", lambda: litert_home)
    monkeypatch.setattr("hermes_cli.litert_runtime.supervisor.litert_lm_home", lambda: litert_home)
    eng.invalidate_probe_cache()
    yield root
    eng.invalidate_probe_cache()


def _stage(model_id: str = "qwen4-35b-a3b-q4"):
    from hermes_cli.litert_runtime.paths import installed_model_path

    path = installed_model_path(model_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"weights")
    return path


def _endpoint(model_id: str = "qwen4-35b-a3b-q4") -> LitertEndpoint:
    return LitertEndpoint(base_url="http://127.0.0.1:18437/v1", api_key="no-key-required",
                          served_model_name=model_id, pid=4321, port=18437)


def test_engine_identity_and_contract():
    e = eng.LitertLocalEngine()
    assert e.name == "litert"
    assert e.display_name == "LiteRT-LM"
    for method in ("availability", "status", "list_models", "ensure_ready", "load", "eject",
                   "start", "stop", "current_endpoint", "capabilities", "add_model_form",
                   "add_model", "remove_model", "is_available"):
        assert callable(getattr(e, method)), method
    # This base has no agent.local_engine module: the adapter must still import structurally.
    assert eng.seam_available() is False


def test_availability_reports_host_venv_probe_and_version(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    monkeypatch.setattr("hermes_cli.litert_runtime.probe.host_supported",
                        lambda: (False, "LiteRT-LM NVIDIA needs Linux x86_64 or Windows x64"))
    a = e.availability()
    assert a.installed is False and "Linux x86_64" in (a.reason or "")

    monkeypatch.setattr("hermes_cli.litert_runtime.probe.host_supported",
                        lambda: (True, "linux-x86_64"))
    monkeypatch.setattr("hermes_cli.litert_runtime.venv.venv_ready", lambda: False)
    a = e.availability()
    assert a.installed is False and "hermes litert install" in (a.reason or "")

    monkeypatch.setattr("hermes_cli.litert_runtime.venv.venv_ready", lambda: True)
    monkeypatch.setattr(eng, "_probe_snapshot",
                        lambda: Probe(ok=False, reason="RTX 2080 is older than RTX 30-series"))
    a = e.availability()
    assert a.installed is False and "RTX 30" in (a.reason or "")

    monkeypatch.setattr(eng, "_probe_snapshot", lambda: _OK_PROBE)
    from hermes_cli.litert_runtime.paths import venv_dir
    dist = (venv_dir() / "lib" / "python3.12" / "site-packages"
            / "litert_lm_nightly-1.2.3.dev0.dist-info")
    dist.mkdir(parents=True)
    a = e.availability()
    assert a.installed is True and a.version == "1.2.3.dev0"


def test_status_reports_running_and_enabled_flag(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: None)
    monkeypatch.setattr(eng, "_enabled", lambda: False)
    s = e.status()
    assert s.server_running is False and s.stopped is True and s.detail is None

    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: _endpoint())
    monkeypatch.setattr(eng, "_enabled", lambda: True)
    s = e.status()
    assert s.server_running is True and s.stopped is False and s.detail == "qwen4-35b-a3b-q4"


def test_list_models_states_and_metadata(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    assert e.list_models() == []
    _stage("qwen4-35b-a3b-q4")

    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: None)
    monkeypatch.setattr(eng, "_enabled", lambda: False)
    rows = e.list_models()
    assert [m.id for m in rows] == ["qwen4-35b-a3b-q4"]
    assert rows[0].state == "stopped"
    assert rows[0].context_length == eng.CONTEXT_LENGTH == 65536
    assert rows[0].vision is True and rows[0].size_bytes

    monkeypatch.setattr(eng, "_enabled", lambda: True)
    assert e.list_models()[0].state == "not_running"

    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: _endpoint("qwen4-35b-a3b-q4"))
    assert e.list_models()[0].state == "loaded"

    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: _endpoint("qwen4-35b-a3b-q3"))
    assert e.list_models()[0].state == "unloaded"


def test_ensure_ready_rejects_unknown_and_unstaged(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    monkeypatch.setattr("hermes_cli.litert_runtime.probe.probe_nvidia", lambda: _OK_PROBE)
    with pytest.raises(eng.EngineUnavailable, match="Unknown LiteRT-LM model"):
        e.ensure_ready("nope", 30.0)
    with pytest.raises(eng.EngineUnavailable, match="isn't downloaded"):
        e.ensure_ready("qwen4-35b-a3b-q4", 30.0)
    monkeypatch.setattr("hermes_cli.litert_runtime.probe.probe_nvidia",
                        lambda: Probe(ok=False, reason="no NVIDIA GPU"))
    with pytest.raises(eng.EngineUnavailable, match="no NVIDIA GPU"):
        e.ensure_ready("qwen4-35b-a3b-q4", 30.0)


def test_ensure_ready_starts_server_within_budget(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    _stage("qwen4-35b-a3b-q4")
    monkeypatch.setattr("hermes_cli.litert_runtime.probe.probe_nvidia", lambda: _OK_PROBE)
    monkeypatch.setattr(eng, "SEAM_PRESENT", False)
    calls: list[LitertEndpoint | None] = [None, _endpoint("qwen4-35b-a3b-q4")]
    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: calls.pop(0))
    captured: dict = {}

    class _Sup:
        base_url = "http://127.0.0.1:18437/v1"

    def fake_ensure(mid, **kw):
        captured["mid"] = mid
        captured.update(kw)
        return _Sup()

    monkeypatch.setattr("hermes_cli.litert_runtime.supervisor.ensure_started", fake_ensure)
    endpoint = e.ensure_ready("qwen4-35b-a3b-q4", 45.0)
    assert endpoint == eng.EngineEndpoint("http://127.0.0.1:18437/v1", "no-key-required")
    assert captured["mid"] == "qwen4-35b-a3b-q4"
    assert captured["timeout_s"] == 45.0
    # No seam: legacy one-GPU rule stays (stop llama.cpp before starting LiteRT).
    assert captured["stop_other_engines"] is True


def test_ensure_ready_uses_seam_gpu_share_instead_of_stopping_llama(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    _stage("qwen4-35b-a3b-q4")
    monkeypatch.setattr("hermes_cli.litert_runtime.probe.probe_nvidia", lambda: _OK_PROBE)
    monkeypatch.setattr(eng, "SEAM_PRESENT", True)
    room: list[tuple[str, int]] = []
    monkeypatch.setitem(sys.modules, "agent.local_engine_gpu",
                        types.SimpleNamespace(make_room=lambda requester, need: room.append((requester, need)) or []))
    calls: list[LitertEndpoint | None] = [None, _endpoint("qwen4-35b-a3b-q4")]
    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: calls.pop(0))
    captured: dict = {}
    monkeypatch.setattr("hermes_cli.litert_runtime.supervisor.ensure_started",
                        lambda mid, **kw: (captured.update(kw, mid=mid),
                                           types.SimpleNamespace(base_url="http://127.0.0.1:18437/v1"))[1])
    e.ensure_ready("qwen4-35b-a3b-q4", 30.0)
    assert room and room[0][0] == "litert" and room[0][1] > 0
    assert captured["stop_other_engines"] is False


def test_load_forces_a_one_token_request(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    monkeypatch.setattr(e, "ensure_ready",
                        lambda mid, budget: eng.EngineEndpoint("http://127.0.0.1:18437/v1", "k"))
    seen: dict = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self):
            return b"{}"

    def fake_urlopen(req, timeout=None):
        seen["url"] = req.full_url
        seen["data"] = req.data
        seen["auth"] = req.headers.get("Authorization")
        return _Resp()

    monkeypatch.setattr(eng.urllib.request, "urlopen", fake_urlopen)
    assert e.load("qwen4-35b-a3b-q4") == "Loaded qwen4-35b-a3b-q4"
    assert seen["url"] == "http://127.0.0.1:18437/v1/chat/completions"
    assert json.loads(seen["data"])["max_tokens"] == 1
    assert seen["auth"] == "Bearer k"


def test_load_failure_is_typed(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    monkeypatch.setattr(e, "ensure_ready",
                        lambda mid, budget: eng.EngineEndpoint("http://127.0.0.1:18437/v1", ""))

    def boom(*_a, **_k):
        raise OSError("connection refused")

    monkeypatch.setattr(eng.urllib.request, "urlopen", boom)
    with pytest.raises(eng.EngineUnavailable, match="failed to load"):
        e.load("qwen4-35b-a3b-q4")


def test_eject_only_stops_a_server_serving_that_model(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    stopped: list[int] = []
    monkeypatch.setattr("hermes_cli.local_engines.stop_litert_engine", lambda: stopped.append(1))
    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: _endpoint("qwen4-35b-a3b-q4"))
    assert "serving qwen4-35b-a3b-q4" in e.eject("qwen4-35b-a3b-q3")
    assert stopped == []
    assert e.eject("qwen4-35b-a3b-q4") == "Ejected qwen4-35b-a3b-q4"
    assert stopped == [1]
    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: None)
    assert "not running" in e.eject("qwen4-35b-a3b-q4")


def test_start_and_stop_drive_the_managed_server(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: None)
    monkeypatch.setattr("hermes_cli.litert_runtime.probe.probe_nvidia", lambda: _OK_PROBE)
    with pytest.raises(eng.EngineUnavailable, match="No LiteRT-LM model is imported"):
        e.start()

    _stage("qwen4-35b-a3b-q4")
    captured: dict = {}

    class _Sup:
        base_url = "http://127.0.0.1:18437/v1"

    def fake_ensure(mid, **kw):
        captured["mid"] = mid
        captured.update(kw)
        return _Sup()

    monkeypatch.setattr("hermes_cli.litert_runtime.supervisor.ensure_started", fake_ensure)
    flags: list[bool] = []
    monkeypatch.setattr(eng, "_set_enabled", lambda value: flags.append(value))
    out = e.start()
    assert "started" in out and captured["mid"] == "qwen4-35b-a3b-q4"
    assert flags == [True]

    monkeypatch.setattr(eng, "_enabled", lambda: True)
    stopped: list[int] = []
    monkeypatch.setattr("hermes_cli.local_engines.stop_litert_engine", lambda: stopped.append(1))
    assert e.stop() == "LiteRT-LM server stopped"
    assert stopped == [1] and flags == [True, False]


def test_current_endpoint_and_capabilities(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: _endpoint())
    assert e.current_endpoint() == eng.EngineEndpoint("http://127.0.0.1:18437/v1", "no-key-required")
    assert e.capabilities("qwen4-35b-a3b-q4") == {"vision": True, "context_length": 65536}
    monkeypatch.setattr("hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
                        lambda config=None: None)
    assert e.current_endpoint() is None


def test_add_model_form_lists_only_unstaged_rows(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    monkeypatch.setattr("hermes_cli.litert_runtime.catalog.staged_model_ids",
                        lambda: ["qwen4-35b-a3b-q4"])
    form = e.add_model_form()
    assert form is not None and form.submit_label == "Import"
    assert form.fields[0].key == "model" and form.fields[0].type == "choice"
    assert "qwen4-35b-a3b-q3" in form.fields[0].choices
    assert "qwen4-35b-a3b-q4" not in form.fields[0].choices
    monkeypatch.setattr("hermes_cli.litert_runtime.catalog.staged_model_ids",
                        lambda: ["qwen4-35b-a3b-q4", "qwen4-35b-a3b-q3", "qwen4-35b-a3b-q2"])
    assert e.add_model_form() is None


def test_add_model_imports_through_the_catalog(hermes_root, monkeypatch):
    e = eng.LitertLocalEngine()
    monkeypatch.setattr("hermes_cli.litert_runtime.probe.probe_nvidia", lambda: _OK_PROBE)
    imported: list[str] = []
    monkeypatch.setattr("hermes_cli.litert_runtime.supervisor.import_model",
                        lambda mid, python="": imported.append(mid) or Path("/x"))
    monkeypatch.setattr(eng, "_enabled", lambda: False)
    model = e.add_model({"model": "qwen4-35b-a3b-q3"})
    assert model.id == "qwen4-35b-a3b-q3" and model.state == "stopped"
    assert imported == ["qwen4-35b-a3b-q3"]
    with pytest.raises(eng.EngineUnavailable, match="Unknown LiteRT-LM model"):
        e.add_model({"model": "nope"})


def test_register_helpers(hermes_root, monkeypatch):
    got: list[object] = []

    class _Ctx:
        def register_local_engine(self, engine_obj):
            got.append(engine_obj)
            return engine_obj

    registered = eng.register(_Ctx())
    assert isinstance(registered, eng.LitertLocalEngine) and got == [registered]
    with pytest.raises(eng.EngineUnavailable):
        eng.register(object())
    # No seam on this build: in-tree registration is a no-op.
    assert eng.register_in_tree() is False

    # With the seam present, register_provider is called once (idempotent afterwards).
    calls: list[object] = []

    class _Reg:
        def get_provider(self, name):
            return calls[0] if calls else None

        def register_provider(self, engine_obj):
            calls.append(engine_obj)

    monkeypatch.setattr(eng, "SEAM_PRESENT", True)
    monkeypatch.setitem(sys.modules, "agent.local_engine_registry", _Reg())
    assert eng.register_in_tree() is True
    assert len(calls) == 1 and calls[0].name == "litert"
    assert eng.register_in_tree() is True and len(calls) == 1


def test_seam_present_suppresses_legacy_provider_surfaces(hermes_root, monkeypatch):
    from hermes_cli import providers
    from hermes_cli.inventory import ConfigContext, inject_litert_runtime_row

    calls: list[str] = []
    monkeypatch.setattr(eng, "seam_available", lambda: True)
    monkeypatch.setattr(eng, "register_in_tree", lambda: calls.append("register") or True)
    ctx = ConfigContext(current_provider="custom", current_model="", current_base_url="",
                        user_providers={}, custom_providers=[])
    rows, litert = inject_litert_runtime_row([{"slug": "nous"}], ctx)
    assert rows == [{"slug": "nous"}] and litert is None
    assert calls == ["register"]
    assert providers._litert_pdef() is None


def test_write_serve_config_lists_every_staged_model(hermes_root):
    from hermes_cli.litert_runtime.supervisor import write_serve_config

    path = write_serve_config(model_ids=["qwen4-35b-a3b-q4", "qwen4-35b-a3b-q3",
                                         "qwen4-35b-a3b-q4"])
    data = json.loads(path.read_text(encoding="utf-8"))
    assert list(data["models"]) == ["qwen4-35b-a3b-q4", "qwen4-35b-a3b-q3"]
    assert data["models"]["qwen4-35b-a3b-q3"]["backend"] == "npu"
    assert data["default"]["max_num_tokens"] == 65536


def test_supervisor_can_skip_stopping_llama_on_the_seam(hermes_root, monkeypatch):
    from hermes_cli.litert_runtime import supervisor as sup_mod

    stops: list[int] = []
    monkeypatch.setattr("hermes_cli.local_engines.stop_llama_engine", lambda: stops.append(1))
    monkeypatch.setattr(sup_mod.LitertSupervisor, "_existing_endpoint",
                        staticmethod(lambda: _endpoint("qwen4-35b-a3b-q4")))
    sup = sup_mod.LitertSupervisor(model_id="qwen4-35b-a3b-q4", port=18437)
    sup.start(stop_other_engines=False)
    assert stops == [] and sup.pid == 4321 and sup._adopted is True
