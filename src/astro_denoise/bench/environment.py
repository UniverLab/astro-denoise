"""Machine and software environment behind a benchmark report.

Cost numbers (wall time, peak RSS) only compare fairly when the machine and
the software that produced them are known, so every report carries this
block. Collection must never fail a run: any field that cannot be read is
recorded as ``"unknown"`` and its reason is listed under the ``unknown``
mapping of the same block.

Only the standard library is used and nothing is read from ``data/``.
"""

from __future__ import annotations

import json
import os
import platform
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from subprocess import run
from typing import Any

UNKNOWN = "unknown"

_PACKAGES = ("numpy", "scipy", "astropy", "scikit-image", "sep", "photutils")
_METHOD_PACKAGES = ("torch", "bm3d")
_CPU_MODEL_KEYS = ("model name", "Model", "cpu model", "cpu")
_NVIDIA_SMI = "nvidia-smi"
_GIB = 1024**3
_PROBE_SCRIPT = """
import json
import platform
from importlib.metadata import version

result = {"python": platform.python_version()}
for name in ("torch", "bm3d"):
    try:
        result[name] = version(name)
    except Exception:
        result[name] = None
print(json.dumps(result))
"""


def _safe(read: Callable[..., Any], *args: Any) -> tuple[Any, str | None]:
    """Call ``read``; return (value, None) or (UNKNOWN, reason) on any failure."""
    try:
        return read(*args), None
    except Exception as exc:  # collection must never fail a run
        return UNKNOWN, f"{type(exc).__name__}: {exc}"


# ---------------------------------------------------------------------------
# CPU and memory
# ---------------------------------------------------------------------------


def _cpuinfo() -> list[dict[str, str]]:
    """Parse /proc/cpuinfo into one mapping per (logical) processor block."""
    blocks: list[dict[str, str]] = []
    current: dict[str, str] = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if not line.strip():
            if current:
                blocks.append(current)
                current = {}
            continue
        key, sep, value = line.partition(":")
        if sep:
            current[key.strip()] = value.strip()
    if current:
        blocks.append(current)
    return blocks


def _cpu_model() -> str:
    try:
        blocks = _cpuinfo()
    except OSError:
        blocks = []
    for block in blocks:
        for key in _CPU_MODEL_KEYS:
            if block.get(key):
                return block[key]
    model = platform.processor().strip()
    if not model:
        raise RuntimeError("no CPU model reported by /proc/cpuinfo or platform.processor()")
    return model


def _physical_cores() -> int:
    pairs = {
        (block["physical id"], block["core id"])
        for block in _cpuinfo()
        if "physical id" in block and "core id" in block
    }
    if not pairs:
        raise RuntimeError("/proc/cpuinfo does not report physical/core id pairs")
    return len(pairs)


def _logical_cores() -> int:
    count = os.cpu_count()
    if not count:
        raise RuntimeError("os.cpu_count() reported no logical cores")
    return count


def _meminfo_bytes() -> int:
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("/proc/meminfo has no MemTotal entry")


def _total_ram_gb() -> float:
    total = 0
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        phys_pages = os.sysconf("SC_PHYS_PAGES")
        if page_size > 0 and phys_pages > 0:
            total = page_size * phys_pages
    except (AttributeError, ValueError, OSError):
        total = 0
    if total <= 0:
        total = _meminfo_bytes()
    return round(total / _GIB, 2)


def _load_average() -> float:
    return round(os.getloadavg()[0], 2)


# ---------------------------------------------------------------------------
# GPU
# ---------------------------------------------------------------------------


def _gpu() -> tuple[str, float | str]:
    """(model, memory_mb) of the first visible GPU, or ("none", "none")."""
    try:
        proc = run(
            [_NVIDIA_SMI, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (FileNotFoundError, PermissionError):
        return "none", "none"
    if proc.returncode != 0 or not proc.stdout.strip():
        return "none", "none"
    name, sep, memory = proc.stdout.strip().splitlines()[0].partition(",")
    if not sep or not name.strip():
        return "none", "none"
    return name.strip(), round(float(memory.strip()), 1)


def _uname() -> tuple[str, str]:
    info = platform.uname()
    return f"{info.system} {info.release}".strip(), info.version


# ---------------------------------------------------------------------------
# packages and the method's own interpreter
# ---------------------------------------------------------------------------


def _packages() -> tuple[dict[str, str], dict[str, str]]:
    """Versions of the packages that decide the numbers, plus failure reasons."""
    values: dict[str, str] = {}
    reasons: dict[str, str] = {}
    for name in _PACKAGES:
        value, reason = _safe(version, name)
        if reason:
            values[name] = UNKNOWN
            reasons[f"packages.{name}"] = reason
        else:
            values[name] = str(value)
    return values, reasons


def _installed_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "none"


def _probe_interpreter(python: str) -> dict[str, Any]:
    proc = run(
        [python, "-c", _PROBE_SCRIPT], capture_output=True, text=True, timeout=30, check=True
    )
    for line in reversed(proc.stdout.strip().splitlines()):
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict) and parsed.get("python"):
            return parsed
    raise RuntimeError(f"{python} probe printed no JSON status")


def _method_interpreter(method_python: str | None) -> tuple[dict[str, str], dict[str, str]]:
    """Python/torch/bm3d of the interpreter that runs the method."""
    keys = ("method_python_version", "method_torch", "method_bm3d")
    payload_keys = ("python", *_METHOD_PACKAGES)
    if method_python is None:
        values: dict[str, str] = {}
        reasons: dict[str, str] = {}
        py_ver, py_reason = _safe(platform.python_version)
        values["method_python_version"] = str(py_ver)
        if py_reason:
            reasons["method_python_version"] = py_reason
        for key, name in zip(keys[1:], _METHOD_PACKAGES, strict=True):
            value, reason = _safe(_installed_version, name)
            if reason:
                values[key] = UNKNOWN
                reasons[key] = reason
            else:
                values[key] = str(value)
        return values, reasons
    payload, reason = _safe(_probe_interpreter, method_python)
    if reason:
        return {key: UNKNOWN for key in keys}, dict.fromkeys(keys, reason)
    return {
        key: "none" if payload.get(name) is None else str(payload[name])
        for key, name in zip(keys, payload_keys, strict=True)
    }, {}


# ---------------------------------------------------------------------------
# device
# ---------------------------------------------------------------------------

_NO_DEVICE_REASON = "no device reported by the method"


def _infer_device(device: str | None, gpu_model: str, method_torch: str) -> tuple[str, str | None]:
    """The device a run used: the method's own value, else inferred.

    A method that reports its device keeps it. A method that does not is on
    the CPU when the host has no visible GPU, or when the method's own
    interpreter does not even install torch (classic CPU methods). Anything
    else is genuinely unknown and carries its reason.
    """
    if device is not None:
        return device, None
    if gpu_model == "none":
        return "cpu", None
    if gpu_model != UNKNOWN and method_torch == "none":
        return "cpu", None
    return UNKNOWN, _NO_DEVICE_REASON


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------


def collect_environment(
    *, device: str | None = None, method_python: str | None = None
) -> dict[str, Any]:
    """Describe the machine and software of a run as one report block.

    ``method_python`` is the interpreter that runs the method when it is not
    the benchmark's own; ``device`` is what the method reported using.
    """
    values: dict[str, Any] = {}
    reasons: dict[str, str] = {}

    def put(key: str, read: Callable[..., Any], *args: Any) -> None:
        value, reason = _safe(read, *args)
        if reason:
            values[key] = UNKNOWN
            reasons[key] = reason
        else:
            values[key] = value

    put("cpu_model", _cpu_model)
    put("cpu_cores_physical", _physical_cores)
    put("cpu_cores_logical", _logical_cores)
    put("total_ram_gb", _total_ram_gb)

    gpu, gpu_reason = _safe(_gpu)
    if gpu_reason:
        values["gpu_model"] = values["gpu_mem_mb"] = UNKNOWN
        reasons["gpu_model"] = reasons["gpu_mem_mb"] = gpu_reason
    else:
        values["gpu_model"], values["gpu_mem_mb"] = gpu

    uname, uname_reason = _safe(_uname)
    if uname_reason:
        values["os"] = values["kernel"] = UNKNOWN
        reasons["os"] = reasons["kernel"] = uname_reason
    else:
        values["os"], values["kernel"] = uname

    put("python_version", platform.python_version)
    values["packages"], package_reasons = _packages()
    reasons.update(package_reasons)
    interpreter_values, interpreter_reasons = _method_interpreter(method_python)
    values.update(interpreter_values)
    reasons.update(interpreter_reasons)

    put("load_avg_1min", _load_average)
    device_value, device_reason = _infer_device(
        device, str(values["gpu_model"]), str(values["method_torch"])
    )
    values["device"] = device_value
    if device_reason:
        reasons["device"] = device_reason
    values["unknown"] = reasons
    return values
