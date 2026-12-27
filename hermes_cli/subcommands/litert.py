"""``hermes litert`` — probe, install, import, serve for NVIDIA RTX 30+.

This is the test path for a 4090. llama.cpp remains ``hermes model`` → Local
models. Do not set ``model.context_length``.
"""

from __future__ import annotations


def build_litert_parser(subparsers) -> None:
    """Attach the ``litert`` subcommand to ``subparsers``."""
    parser = subparsers.add_parser(
        "litert",
        help="Managed LiteRT-LM engine (NVIDIA RTX 30+). llama.cpp stays the default local engine.",
        description=(
            "Install an isolated LiteRT-LM venv, import one Qwen4 .litertlm, and serve "
            "OpenAI-compatible HTTP on 127.0.0.1:18437 (TensorRT-RTX backend `npu` from config.json). "
            "llama.cpp remains the beginner Local models path."
        ),
    )
    sub = parser.add_subparsers(dest="litert_cmd", required=True)
    sub.add_parser("status", help="Probe GPU, venv, catalog, and live endpoint")
    inst = sub.add_parser("install", help="Create isolated runtimes/litert/.venv and pip-install wheels")
    inst.add_argument("--python", default="", help="CPython 3.11–3.13 (uv fetches 3.12 if omitted)")
    sub.add_parser("recommend", help="Print catalog with a * on the Qwen4 file for this GPU")
    imp = sub.add_parser("import", help="Download one catalog .litertlm into the isolated LiteRT home")
    imp.add_argument("--model", default="", help="Catalog id (default: recommended for this GPU)")
    imp.add_argument("--python", default="")
    start = sub.add_parser("start", help="Import if needed and serve on 127.0.0.1:18437")
    start.add_argument("--model", default="")
    start.add_argument("--python", default="")
    use = sub.add_parser("use", help="Start and persist as model.provider=litert (no context_length pin)")
    use.add_argument("--model", default="")
    use.add_argument("--python", default="")
    sub.add_parser("stop", help="Stop the managed litert-lm serve process")
    parser.set_defaults(func=_dispatch_litert)


def _dispatch_litert(args) -> int:
    from hermes_cli.litert_cmd import cmd_litert

    return cmd_litert(args)
