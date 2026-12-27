"""Contracts for the managed LiteRT-LM engine (NVIDIA RTX 30+ sibling).

llama.cpp stays the beginner default. These tests do not install wheels or
talk to a GPU.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pytest

from hermes_cli.config_defaults import DEFAULT_CONFIG
from hermes_cli.litert_runtime.catalog import catalog_models, huggingface_import_argv, recommend_model
from hermes_cli.litert_runtime.paths import LISTEN_PORT, NVIDIA_BACKEND, PACKAGES, listen_port
from hermes_cli.litert_runtime.probe import parse_compute_cap, parse_nvidia_smi_row, rtx30_or_newer
from hermes_cli.litert_runtime.supervisor import serve_argv, write_serve_config
from hermes_cli.providers import LITERT_ALIASES, LITERT_PROVIDER_ID, LLAMACPP_PROVIDER_ID


@pytest.fixture
def hermes_root(tmp_path, monkeypatch):
    root = tmp_path / "hermes-root"
    home = tmp_path / ".hermes"
    home.mkdir()
    root.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr("hermes_constants.get_default_hermes_root", lambda: root)
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: home)
    # litert-lm keeps its own model store under $HOME/.litert-lm; never read the
    # developer's real one from tests.
    litert_home = tmp_path / ".litert-lm"
    monkeypatch.setattr("hermes_cli.litert_runtime.paths.litert_lm_home", lambda: litert_home)
    monkeypatch.setattr("hermes_cli.litert_runtime.supervisor.litert_lm_home", lambda: litert_home)
    return root


def test_llama_cpp_stays_the_default_local_engine():
    lr = DEFAULT_CONFIG["local_runtime"]
    assert lr["enabled"] is False
    assert lr["litert"]["enabled"] is False
    assert lr["litert"]["port"] == LISTEN_PORT == 18437
    assert LLAMACPP_PROVIDER_ID == "llamacpp"
    assert LITERT_PROVIDER_ID == "litert"
    assert "litert-lm" in LITERT_ALIASES


def test_catalog_recommends_q4_on_24gb_q3_on_16gb():
    ids = [row["id"] for row in catalog_models()]
    assert ids == ["qwen4-35b-a3b-q4", "qwen4-35b-a3b-q3", "qwen4-35b-a3b-q2"]
    assert recommend_model(24)["id"] == "qwen4-35b-a3b-q4"
    assert recommend_model(23.9)["id"] == "qwen4-35b-a3b-q4"
    assert recommend_model(16)["id"] == "qwen4-35b-a3b-q3"
    assert recommend_model(12)["id"] == "qwen4-35b-a3b-q2"
    assert recommend_model(8) is None
    q4 = catalog_models()[0]
    cmd = huggingface_import_argv(Path("/tmp/litert-lm"), q4)
    assert cmd[1:] == [
        "import",
        "--from-huggingface-repo=litert-community/Qwen4-35B-A3B",
        "qwen4-35b-a3b.litertlm",
        "qwen4-35b-a3b-q4",
    ]
    for row in catalog_models():
        assert row["repo"] == "litert-community/Qwen4-35B-A3B"
        assert str(row["filename"]).endswith(".litertlm")


def test_probe_rejects_turing_accepts_ampere():
    assert parse_compute_cap("8.9") == (8, 9)
    assert parse_compute_cap("7.5") == (7, 5)
    assert rtx30_or_newer("NVIDIA GeForce RTX 4090", "8.9") is True
    assert rtx30_or_newer("NVIDIA GeForce RTX 2080 Ti", "7.5") is False
    name, mib, cap = parse_nvidia_smi_row("NVIDIA GeForce RTX 4090, 24564, 8.9")
    assert name.startswith("NVIDIA")
    assert mib == 24564
    assert cap == "8.9"


def test_write_serve_config_caps_context_at_hermes_agent_floor(hermes_root):
    path = write_serve_config(model_id="qwen4-35b-a3b-q4")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["default"]["backend"] == NVIDIA_BACKEND
    assert payload["default"]["max_num_tokens"] == 65_536
    assert payload["models"]["qwen4-35b-a3b-q4"]["max_num_tokens"] == 65_536


def test_serve_argv_is_loopback_npu_and_private_port():
    cmd = serve_argv(
        Path("/tmp/litert-lm"), host="127.0.0.1", port=18437,
        config_path=Path("/tmp/config.json"),
        model_path=Path("/tmp/qwen.litertlm"),
    )
    assert cmd[0].endswith("litert-lm")
    assert cmd[1] == "serve"
    assert NVIDIA_BACKEND == "npu"
    assert "--host=127.0.0.1" in cmd
    assert "--port=18437" in cmd
    assert any(part.startswith("--config=") for part in cmd)
    assert not any(part.startswith("--backend") for part in cmd)
    assert not any(part.startswith("--preload_model") for part in cmd)
    assert "8000" not in " ".join(cmd)
    assert "1449" not in " ".join(cmd)
    assert PACKAGES == ("litert-lm-nightly", "ai-edge-litert-sdk-nvidia-nightly")
    forced = serve_argv(Path("/tmp/litert-lm"), backend="cpu")
    assert not any(part.startswith("--backend") for part in forced)


def test_listen_port_reads_nested_config():
    assert listen_port(None) == 18437
    assert listen_port({"local_runtime": {"litert": {"port": 19999}}}) == 19999
    assert listen_port({"local_runtime": {"litert": {"port": 0}}}) == 18437


def test_cli_parser_wires_status_and_use():
    parser = argparse.ArgumentParser(prog="hermes")
    sub = parser.add_subparsers(dest="command")
    from hermes_cli.subcommands.litert import build_litert_parser

    build_litert_parser(sub)
    status = parser.parse_args(["litert", "status"])
    assert status.litert_cmd == "status"
    assert callable(status.func)
    use = parser.parse_args(["litert", "use", "--model", "qwen4-35b-a3b-q4"])
    assert use.litert_cmd == "use"
    assert use.model == "qwen4-35b-a3b-q4"


def test_registry_lists_litert():
    from hermes_cli.subcommands._registry import SUBCOMMAND_ENTRIES

    names = {name for entry in SUBCOMMAND_ENTRIES for name in entry.names}
    assert "litert" in names
    assert "model" in names


def test_staged_file_injects_picker_row(hermes_root, monkeypatch):
    from hermes_cli.inventory import ConfigContext, inject_litert_runtime_row
    from hermes_cli.litert_runtime.paths import models_dir

    monkeypatch.setattr(
        "hermes_cli.litert_runtime.probe.nvidia_driver_present",
        lambda: True,
    )
    dest = models_dir()
    dest.mkdir(parents=True)
    (dest / "qwen4-35b-a3b.litertlm").write_bytes(b"fake")
    ctx = ConfigContext(
        current_provider="openrouter", current_model="x", current_base_url="",
        user_providers={}, custom_providers=[],
    )
    rows, litert = inject_litert_runtime_row([], ctx)
    assert litert is not None
    assert litert["slug"] == "litert"
    assert "qwen4-35b-a3b-q4" in litert["models"]
    assert rows[-1]["slug"] == "litert"


def test_cpu_host_does_not_get_litert_picker(hermes_root, monkeypatch):
    from hermes_cli.inventory import ConfigContext, inject_litert_runtime_row
    from hermes_cli.litert_runtime.paths import models_dir
    from hermes_cli.litert_runtime.probe import Probe
    from hermes_cli.model_setup_flows_litert import litert_available

    monkeypatch.setattr(
        "hermes_cli.litert_runtime.probe.nvidia_driver_present",
        lambda: False,
    )
    monkeypatch.setattr(
        "hermes_cli.model_setup_flows_litert.probe_nvidia",
        lambda: Probe(ok=False, reason="nvidia-smi not found"),
    )
    dest = models_dir()
    dest.mkdir(parents=True)
    (dest / "qwen4-35b-a3b.litertlm").write_bytes(b"fake")
    ctx = ConfigContext(
        current_provider="openrouter", current_model="x", current_base_url="",
        user_providers={}, custom_providers=[],
    )
    rows, litert = inject_litert_runtime_row([], ctx)
    assert litert is None
    assert rows == []
    assert litert_available() is False


def test_resolve_litert_fails_typed_when_down(monkeypatch):
    from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError, _resolve_litert_runtime

    monkeypatch.setattr(
        "hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
        lambda config=None: None,
    )
    # Engine installed, server not up yet → retryable "may still be starting".
    monkeypatch.setattr("hermes_cli.litert_runtime.venv.venv_ready", lambda: True)

    class _Rp:
        def load_config(self):
            return {"local_runtime": {"litert": {"enabled": True}}}

    monkeypatch.setattr("hermes_cli.runtime_provider_custom._rp", lambda: _Rp())
    with pytest.raises(LocalRuntimeUnavailableError) as exc:
        _resolve_litert_runtime("litert", None)
    assert exc.value.retryable is True


def test_resolve_litert_reports_missing_engine(monkeypatch):
    """Enabled + no server + venv missing → install hint (non-retryable), like llama.cpp."""
    from hermes_cli.runtime_provider_custom import LocalRuntimeUnavailableError, _resolve_litert_runtime

    monkeypatch.setattr(
        "hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
        lambda config=None: None,
    )
    monkeypatch.setattr("hermes_cli.litert_runtime.venv.venv_ready", lambda: False)

    class _Rp:
        def load_config(self):
            return {"local_runtime": {"litert": {"enabled": True}}}

    monkeypatch.setattr("hermes_cli.runtime_provider_custom._rp", lambda: _Rp())
    with pytest.raises(LocalRuntimeUnavailableError) as exc:
        _resolve_litert_runtime("litert", None)
    assert exc.value.retryable is False
    assert "hermes litert install" in str(exc.value)


def test_staged_row_is_current_by_managed_base_url(hermes_root, monkeypatch):
    """A live session resolves provider ``custom`` + the managed base_url; the row stays current."""
    from hermes_cli.inventory import ConfigContext, inject_litert_runtime_row
    from hermes_cli.litert_runtime.endpoint import LitertEndpoint
    from hermes_cli.litert_runtime.paths import models_dir

    monkeypatch.setattr("hermes_cli.litert_runtime.probe.nvidia_driver_present", lambda: True)
    dest = models_dir()
    dest.mkdir(parents=True)
    (dest / "qwen4-35b-a3b.litertlm").write_bytes(b"fake")
    endpoint = LitertEndpoint(
        base_url="http://127.0.0.1:18437/v1", api_key="no-key-required",
        served_model_name="qwen4-35b-a3b-q4", pid=1234, port=18437,
    )
    monkeypatch.setattr(
        "hermes_cli.litert_runtime.endpoint.resolve_litert_endpoint",
        lambda config=None: endpoint,
    )
    ctx = ConfigContext(
        current_provider="custom", current_model="qwen4-35b-a3b-q4",
        current_base_url="http://127.0.0.1:18437/v1", user_providers={}, custom_providers=[],
    )
    _rows, litert = inject_litert_runtime_row([], ctx)
    assert litert is not None
    assert litert["slug"] == "litert"
    assert litert["source"] == "litert-runtime"
    assert litert["is_current"] is True


def test_model_flow_litert_refuses_when_managed(monkeypatch):
    """Upstream's _model_flow_local refuses in managed installs; the LiteRT flow must too."""
    from hermes_cli import config as config_mod
    from hermes_cli import main_provider_setup, model_setup_flows_litert as flow
    from hermes_cli.litert_runtime import supervisor
    from hermes_cli.litert_runtime.probe import Probe

    monkeypatch.setattr(
        flow, "probe_nvidia",
        lambda: Probe(ok=True, reason="", name="NVIDIA GeForce RTX 4090",
                      vram_mib=24564, compute_cap="8.9", platform="linux-x86_64"),
    )
    monkeypatch.setattr(flow, "recommend_model", lambda _vram: {"id": "qwen4-35b-a3b-q4"})
    monkeypatch.setattr(flow, "staged_model_ids", lambda: [])
    monkeypatch.setattr(
        flow, "catalog_models",
        lambda: ({"id": "qwen4-35b-a3b-q4", "name": "Qwen4 35B-A3B Q4",
                  "min_vram_gb": 24, "disk_gb": 27.4, "filename": "qwen4-35b-a3b.litertlm"},),
    )
    monkeypatch.setattr(main_provider_setup, "_prompt_provider_choice", lambda *a, **k: 0)
    monkeypatch.setattr(config_mod, "is_managed", lambda: True)
    errors = []
    monkeypatch.setattr(
        config_mod, "managed_error",
        lambda action="modify configuration": errors.append(action),
    )
    called = []
    monkeypatch.setattr(supervisor, "ensure_started", lambda *a, **k: called.append("start"))
    monkeypatch.setattr(supervisor, "import_model", lambda *a, **k: called.append("import"))
    monkeypatch.setattr(
        "hermes_cli.litert_runtime.activate.persist_litert_selection",
        lambda *a, **k: called.append("persist"),
    )
    flow._model_flow_litert({})
    assert errors == ["activate a local model"]
    assert called == []


def test_persist_drops_context_length(hermes_root, monkeypatch):
    saved = {}

    def fake_persist(selected, provider, *, base_url=None, finish=None, **_kw):
        cfg = {"model": {"default": selected, "provider": provider, "context_length": 8192},
               "local_runtime": {}}
        model = cfg["model"]
        if base_url is not None:
            model["base_url"] = base_url
        if finish is not None:
            finish(cfg, model)
        saved.update(cfg)
        return model

    monkeypatch.setattr("hermes_cli.config.load_config", lambda: {"local_runtime": {}})
    monkeypatch.setattr("hermes_cli.model_setup_flows_common._persist_model", fake_persist)
    from hermes_cli.litert_runtime.activate import persist_litert_selection

    persist_litert_selection("qwen4-35b-a3b-q4")
    assert "context_length" not in saved["model"]
    assert saved["model"]["provider"] == "litert"
    assert saved["local_runtime"]["litert"]["enabled"] is True
    assert "18437" in saved["model"]["base_url"]


def test_auth_aliases_litert_like_llamacpp():
    from hermes_cli.auth import resolve_provider

    assert resolve_provider("litert") == "custom"
    assert resolve_provider("litert-lm") == "custom"
    assert resolve_provider("llamacpp") == "custom"


def test_duplicate_start_adopts_existing_endpoint(hermes_root, monkeypatch):
    """A second `hermes litert start`/`use` for the same model adopts; it never spawns."""
    from hermes_cli.litert_runtime import supervisor as sup_mod
    from hermes_cli.litert_runtime.endpoint import LitertEndpoint

    endpoint = LitertEndpoint(
        base_url="http://127.0.0.1:18437/v1", api_key="no-key-required",
        served_model_name="qwen4-35b-a3b-q4", pid=4321, port=18437,
    )
    monkeypatch.setattr(sup_mod.LitertSupervisor, "_existing_endpoint", staticmethod(lambda: endpoint))
    monkeypatch.setattr("hermes_cli.local_engines.stop_llama_engine", lambda: None)

    def _boom(self):
        raise AssertionError("duplicate start must adopt, not spawn")

    monkeypatch.setattr(sup_mod.LitertSupervisor, "_spawn", _boom)
    sup = sup_mod.LitertSupervisor(model_id="qwen4-35b-a3b-q4", port=18437)
    sup.start()
    assert sup._adopted is True
    assert sup.pid == 4321
    assert sup.base_url == endpoint.base_url


def test_restart_refuses_unrecorded_server(hermes_root, monkeypatch):
    """A different model on our port with no Hermes state record is never replaced blindly."""
    from hermes_cli.litert_runtime import supervisor as sup_mod
    from hermes_cli.litert_runtime.endpoint import LitertEndpoint

    endpoint = LitertEndpoint(
        base_url="http://127.0.0.1:18437/v1", api_key="no-key-required",
        served_model_name="qwen4-35b-a3b-q3", pid=999, port=18437,
    )
    monkeypatch.setattr(sup_mod.LitertSupervisor, "_existing_endpoint", staticmethod(lambda: endpoint))
    monkeypatch.setattr("hermes_cli.local_engines.stop_llama_engine", lambda: None)
    sup = sup_mod.LitertSupervisor(model_id="qwen4-35b-a3b-q4", port=18437)
    with pytest.raises(RuntimeError, match="no Hermes"):
        sup.start()


def test_wait_health_requires_requested_model(hermes_root, monkeypatch):
    """HTTP 200 from another server/model on the port must not count as healthy."""
    from hermes_cli.litert_runtime import supervisor as sup_mod

    class _Proc:
        returncode = None
        pid = 111

        def poll(self):
            return None

    class _Resp:
        status = 200
        _body = json.dumps({"object": "list", "data": [{"id": "other-model"}]}).encode()

        def read(self):
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(sup_mod.urllib.request, "urlopen", lambda *a, **k: _Resp())
    sup = sup_mod.LitertSupervisor(model_id="qwen4-35b-a3b-q4", port=18437)
    sup.proc = _Proc()
    assert sup._serves_model() is False
    with pytest.raises(TimeoutError):
        sup._wait_health(1)


def test_stop_state_pid_ignores_reused_pid(tmp_path):
    """Stale state whose create_time does not match the live pid must never signal it."""
    import os

    from hermes_cli.local_engines import stop_state_pid

    path = tmp_path / "server.json"
    path.write_text(
        json.dumps({"pid": os.getpid(), "create_time": 1.0, "owner_pid": 0}), encoding="utf-8"
    )
    assert stop_state_pid(path) is None
    assert not path.exists()


def test_stop_state_pid_respects_live_other_owner(tmp_path):
    import subprocess

    import psutil

    from hermes_cli.local_engines import stop_state_pid

    server = subprocess.Popen(["sleep", "30"])
    owner = subprocess.Popen(["sleep", "30"])
    try:
        path = tmp_path / "server.json"
        path.write_text(json.dumps({
            "pid": server.pid,
            "create_time": psutil.Process(server.pid).create_time(),
            "owner_pid": owner.pid,
            "owner_create_time": psutil.Process(owner.pid).create_time(),
        }), encoding="utf-8")
        # Gateway teardown respects another live Hermes owner.
        assert stop_state_pid(path, respect_owner=True) is None
        assert server.poll() is None
        assert path.exists()
        # Explicit stop (`hermes litert stop`) still stops the recorded process.
        assert stop_state_pid(path) == server.pid
        server.wait(timeout=10)
        assert not path.exists()
    finally:
        for proc in (server, owner):
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)


def test_import_model_reuses_cli_owned_model(hermes_root, monkeypatch):
    """litert-lm stores models in ~/.litert-lm/models/<id>; staged/import must see that."""
    from hermes_cli.litert_runtime import paths as lp
    from hermes_cli.litert_runtime import supervisor as sup_mod
    from hermes_cli.litert_runtime.catalog import staged_model_ids

    installed = lp.installed_model_path("qwen4-35b-a3b-q4")
    installed.parent.mkdir(parents=True)
    installed.write_bytes(b"weights")
    # Without a Hermes staging marker the CLI-owned model still counts as staged.
    assert "qwen4-35b-a3b-q4" in staged_model_ids()

    def _no_download(*_a, **_k):
        raise AssertionError("existing ~/.litert-lm model must not trigger a re-download")

    monkeypatch.setattr(sup_mod.subprocess, "run", _no_download)
    dest = sup_mod.import_model("qwen4-35b-a3b-q4")
    assert dest.is_file()
