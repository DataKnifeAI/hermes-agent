"""NVIDIA probe for the managed LiteRT-LM engine.

LiteRT's NVIDIA path is pip-only TensorRT-RTX: Linux x86_64 (or Windows x64)
and an RTX 30-series GPU or newer. ``gpu`` is WebGPU/ML Drift; Linux NVIDIA
uses ``--backend=npu``.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import platform
import shutil
import subprocess

logger = logging.getLogger(__name__)

# Ampere (8.0) is RTX 30. Turing (7.5, RTX 20) is not supported.
_MIN_COMPUTE = (8, 0)


@dataclass(frozen=True)
class Probe:
    ok: bool
    reason: str
    name: str = ""
    vram_mib: int = 0
    compute_cap: str = ""
    platform: str = ""

    @property
    def vram_gb(self) -> float:
        return self.vram_mib / 1024.0 if self.vram_mib else 0.0


def parse_compute_cap(text: str) -> tuple[int, int] | None:
    raw = (text or "").strip()
    if not raw or raw.upper() in {"N/A", "[N/A]"}:
        return None
    bits = raw.replace(",", ".").split(".")
    if len(bits) < 2 or not bits[0].isdigit() or not bits[1].isdigit():
        return None
    return int(bits[0]), int(bits[1])


def parse_nvidia_smi_row(csv_text: str) -> tuple[str, int, str]:
    """``name, memory.total [MiB], compute_cap`` → (name, mib, cap). First GPU only."""
    line = ""
    for raw in (csv_text or "").splitlines():
        if raw.strip():
            line = raw.strip()
            break
    if not line:
        return "", 0, ""
    parts = [p.strip() for p in line.split(",")]
    name = parts[0] if parts else ""
    mib = 0
    if len(parts) > 1:
        digits = "".join(ch for ch in parts[1] if ch.isdigit())
        if digits:
            mib = int(digits)
    cap = parts[2] if len(parts) > 2 else ""
    return name, mib, cap


def rtx30_or_newer(name: str, compute_cap: str) -> bool:
    pair = parse_compute_cap(compute_cap)
    if pair is not None:
        return pair >= _MIN_COMPUTE
    lower = (name or "").lower()
    if "rtx" not in lower:
        return False
    for needle in ("rtx 30", "rtx 40", "rtx 50", "rtx 60", "geforce rtx 3", "geforce rtx 4", "geforce rtx 5"):
        if needle in lower:
            return True
    return False


def host_supported() -> tuple[bool, str]:
    """OS/arch gate before nvidia-smi."""
    system = platform.system().lower()
    machine = platform.machine().lower()
    if system == "linux" and machine in {"x86_64", "amd64"}:
        return True, f"linux-{machine}"
    if system == "windows" and machine in {"amd64", "x86_64"}:
        return True, f"windows-{machine}"
    return False, (
        f"LiteRT-LM NVIDIA needs Linux x86_64 or Windows x64; this host is {system}/{machine}. "
        "Use Local models (llama.cpp) instead."
    )


def nvidia_driver_present() -> bool:
    """True when ``nvidia-smi`` is on PATH. Does not run it (picker-safe)."""
    return shutil.which("nvidia-smi") is not None


def probe_nvidia(*, nvidia_smi: str | None = None) -> Probe:
    """Return whether this machine can run the managed NVIDIA LiteRT engine."""
    ok_host, host_label = host_supported()
    if not ok_host:
        return Probe(ok=False, reason=host_label, platform=host_label)

    exe = nvidia_smi or shutil.which("nvidia-smi")
    if not exe:
        return Probe(
            ok=False,
            reason="nvidia-smi not found. Install the NVIDIA driver, then retry. "
            "AMD, Intel, and CPU-only machines stay on Local models (llama.cpp).",
            platform=host_label,
        )
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total,compute_cap", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=8, check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Probe(ok=False, reason=f"nvidia-smi failed: {exc}", platform=host_label)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip().splitlines()
        tail = err[-1] if err else f"rc={proc.returncode}"
        return Probe(ok=False, reason=f"nvidia-smi failed: {tail}", platform=host_label)

    name, mib, cap = parse_nvidia_smi_row(proc.stdout or "")
    if not name:
        return Probe(ok=False, reason="nvidia-smi reported no GPU", platform=host_label)
    if not rtx30_or_newer(name, cap):
        return Probe(
            ok=False,
            reason=(
                f"{name} (compute {cap or 'unknown'}) is older than RTX 30-series. "
                "LiteRT-LM NVIDIA needs Ampere or newer. Use Local models (llama.cpp)."
            ),
            name=name, vram_mib=mib, compute_cap=cap, platform=host_label,
        )
    if mib < 12 * 1024:
        return Probe(
            ok=False,
            reason=(
                f"{name} has {mib / 1024:.1f} GiB VRAM; LiteRT Qwen4 needs about 12 GiB+. "
                "Use Local models (llama.cpp)."
            ),
            name=name, vram_mib=mib, compute_cap=cap, platform=host_label,
        )
    return Probe(ok=True, reason="", name=name, vram_mib=mib, compute_cap=cap, platform=host_label)
