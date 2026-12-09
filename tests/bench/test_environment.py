"""Tests for the environment block every benchmark report carries.

Platform sources are faked so the assertions do not depend on the host.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from astropy.io import fits

from astro_denoise.bench import bench as bench_mod
from astro_denoise.bench import environment as env_mod
from astro_denoise.bench.bench import CURATED_METRIC_KEYS, CuratedOptions, run_benchmark
from astro_denoise.bench.environment import collect_environment

FAKE_METHOD = """
import json, sys
from pathlib import Path
from astropy.io import fits
import numpy as np

def main():
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    with fits.open(args["--input"]) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header
    fits.PrimaryHDU(data=data, header=header).writeto(args["--output"], overwrite=True)
    print(json.dumps({"algorithm": "fake", "status": "ok", "device": "cuda:0"}))

main()
"""

FAKE_METRICS = """
import json, sys
from pathlib import Path

def main():
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    results = {
        "module": "astro-denoise-metrics", "version": "0",
        "completeness": 0.8, "purity": 0.9, "sky_sigma": 1.5,
        "sharpness_sf": 0.4, "flux_snr": 12.0,
        "n_detected": 10, "n_truth": 12,
        "band": args.get("--band"),
    }
    Path(args["--output"]).write_text(json.dumps(results))
    print(json.dumps({"module": "astro-denoise-metrics", "status": "ok"}))

main()
"""

EXPECTED_KEYS = {
    "cpu_model",
    "cpu_cores_physical",
    "cpu_cores_logical",
    "total_ram_gb",
    "gpu_model",
    "gpu_mem_mb",
    "os",
    "kernel",
    "python_version",
    "packages",
    "method_python_version",
    "method_torch",
    "method_bm3d",
    "load_avg_1min",
    "device",
    "unknown",
}


FAKE_CPUINFO = (
    "processor\t: 0\nphysical id\t: 0\ncore id\t\t: 0\nmodel name\t: AMD Ryzen 9 7950X\n\n"
    "processor\t: 1\nphysical id\t: 0\ncore id\t\t: 1\nmodel name\t: AMD Ryzen 9 7950X\n"
)
FAKE_MEMINFO = "MemTotal:       33554432 kB\nMemFree:         1000000 kB\n"


def fake_nvidia_smi(*args, **kwargs):
    """nvidia-smi stand-in reporting one Ada GPU."""
    return subprocess.CompletedProcess(
        args=[], returncode=0, stdout="NVIDIA GeForce RTX 4090, 24564\n", stderr=""
    )


def _fake_env_run(cmd, **kwargs):
    """Fake both nvidia-smi and python -c probe subprocesses."""
    if cmd and cmd[0] == env_mod._NVIDIA_SMI:
        return fake_nvidia_smi(cmd, **kwargs)
    payload = {"python": "3.11.9", "torch": "2.3.0", "bm3d": None}
    return subprocess.CompletedProcess(
        args=cmd, returncode=0, stdout=json.dumps(payload) + "\n", stderr=""
    )


def _fake_env_run_without_torch(cmd, **kwargs):
    """Fake a GPU host whose method interpreter has no torch installed."""
    if cmd and cmd[0] == env_mod._NVIDIA_SMI:
        return fake_nvidia_smi(cmd, **kwargs)
    payload = {"python": "3.11.9", "torch": None, "bm3d": None}
    return subprocess.CompletedProcess(
        args=cmd, returncode=0, stdout=json.dumps(payload) + "\n", stderr=""
    )


def _fake_proc_read(self, *args, **kwargs):
    if str(self) == "/proc/cpuinfo":
        return FAKE_CPUINFO
    if str(self) == "/proc/meminfo":
        return FAKE_MEMINFO
    raise FileNotFoundError(self)


def _fake_platform(monkeypatch):
    monkeypatch.setattr(env_mod, "run", fake_nvidia_smi)
    monkeypatch.setattr(Path, "read_text", _fake_proc_read)
    monkeypatch.setattr(env_mod.os, "cpu_count", lambda: 16)
    monkeypatch.setattr(
        env_mod.os,
        "sysconf",
        lambda name: 4096 if name == "SC_PAGE_SIZE" else 8 * 1024 * 1024,
    )
    monkeypatch.setattr(env_mod.os, "getloadavg", lambda: (1.234, 0.5, 0.25))
    monkeypatch.setattr(
        env_mod.platform,
        "uname",
        lambda: SimpleNamespace(system="Linux", release="6.8.0", version="#1 SMP"),
    )
    monkeypatch.setattr(env_mod.platform, "python_version", lambda: "3.12.3")


@pytest.fixture
def fake_modules(tmp_path, monkeypatch):
    """Materialize fake method + metrics modules on a temp PYTHONPATH."""
    root = tmp_path / "modules"
    for name, body in (
        ("astro_denoise_fake", FAKE_METHOD),
        ("astro_denoise.metrics", FAKE_METRICS),
    ):
        pkg = root / name.replace(".", "/")
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        (pkg / "__main__.py").write_text(textwrap.dedent(body))
    (root / "astro_denoise" / "__init__.py").write_text("")
    monkeypatch.setenv("PYTHONPATH", str(root))
    return root


@pytest.fixture
def fake_dataset(tmp_path):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    rng = np.random.default_rng(0)
    clean = np.full((16, 16), 100.0)
    fits.PrimaryHDU(clean.astype(np.float32)).writeto(data_dir / "p0_clean.fits")
    noisy = clean + rng.normal(0, 2.0, clean.shape)
    fits.PrimaryHDU(noisy.astype(np.float32)).writeto(data_dir / "p0_noisy.fits")
    return data_dir


class TestCollectEnvironment:
    def test_reports_every_field(self, monkeypatch):
        _fake_platform(monkeypatch)
        env = collect_environment(device="cpu")

        assert set(env) == EXPECTED_KEYS
        assert env["cpu_model"] == "AMD Ryzen 9 7950X"
        assert env["cpu_cores_physical"] == 2
        assert env["cpu_cores_logical"] == 16
        assert env["total_ram_gb"] == pytest.approx(32.0)
        assert env["gpu_model"] == "NVIDIA GeForce RTX 4090"
        assert env["gpu_mem_mb"] == pytest.approx(24564.0)
        assert env["os"] == "Linux 6.8.0"
        assert env["kernel"] == "#1 SMP"
        assert env["python_version"] == "3.12.3"
        assert env["method_python_version"] == "3.12.3"
        assert env["load_avg_1min"] == pytest.approx(1.23)
        assert env["device"] == "cpu"
        assert env["unknown"] == {}
        assert set(env["packages"]) == {
            "numpy",
            "scipy",
            "astropy",
            "scikit-image",
            "sep",
            "photutils",
        }
        assert all(isinstance(v, str) for v in env["packages"].values())

    def test_meminfo_fallback_when_sysconf_indeterminate(self, monkeypatch):
        _fake_platform(monkeypatch)
        monkeypatch.setattr(env_mod.os, "sysconf", lambda name: -1)
        env = collect_environment(device="cpu")
        assert env["total_ram_gb"] == pytest.approx(32.0)

    def test_unknown_on_failure_and_report_still_valid(self, monkeypatch):
        def boom(*args, **kwargs):
            raise OSError("platform source unavailable")

        monkeypatch.setattr(env_mod.platform, "uname", boom)
        monkeypatch.setattr(env_mod.platform, "python_version", boom)
        monkeypatch.setattr(env_mod.os, "getloadavg", boom)
        monkeypatch.setattr(env_mod.os, "cpu_count", lambda: None)
        monkeypatch.setattr(env_mod.os, "sysconf", boom)
        monkeypatch.setattr(Path, "read_text", boom)
        monkeypatch.setattr(env_mod, "run", boom)
        env = collect_environment()

        for key in (
            "os",
            "kernel",
            "python_version",
            "method_python_version",
            "cpu_cores_logical",
            "total_ram_gb",
            "load_avg_1min",
            "gpu_model",
            "device",
        ):
            assert env[key] == env_mod.UNKNOWN
            assert key in env["unknown"]
        assert env["unknown"]["os"].startswith("OSError")
        assert "platform source unavailable" in env["unknown"]["os"]
        json.dumps(env)  # the report stays serializable

    def test_missing_package_is_unknown_with_reason(self, monkeypatch):
        _fake_platform(monkeypatch)
        real_version = env_mod.version

        def fake_version(name):
            if name == "sep":
                raise PackageNotFoundError(name)
            return real_version(name)

        monkeypatch.setattr(env_mod, "version", fake_version)
        env = collect_environment(device="cpu")
        assert env["packages"]["sep"] == env_mod.UNKNOWN
        assert "packages.sep" in env["unknown"]

    def test_gpu_absent_is_explicit_none(self, monkeypatch):
        def missing(*args, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        monkeypatch.setattr(env_mod, "run", missing)
        env = collect_environment()
        assert env["gpu_model"] == "none"
        assert env["gpu_mem_mb"] == "none"
        # no GPU visible -> the method necessarily ran on the CPU
        assert env["device"] == "cpu"
        assert "device" not in env["unknown"]

    def test_gpu_no_csv_line_is_explicit_none(self, monkeypatch):
        def no_gpu(*args, **kwargs):
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout="No devices were found\n", stderr=""
            )

        monkeypatch.setattr(env_mod, "run", no_gpu)
        env = collect_environment()
        assert env["gpu_model"] == "none"
        assert env["gpu_mem_mb"] == "none"
        assert env["device"] == "cpu"
        assert "device" not in env["unknown"]

    def test_gpu_host_without_torch_method_is_cpu(self, monkeypatch):
        monkeypatch.setattr(env_mod, "run", _fake_env_run_without_torch)
        env = collect_environment(method_python="/method/venv/bin/python")
        assert env["gpu_model"] == "NVIDIA GeForce RTX 4090"
        assert env["method_torch"] == "none"
        assert env["device"] == "cpu"
        assert "device" not in env["unknown"]

    def test_method_reported_device_is_kept(self, monkeypatch):
        def missing(*args, **kwargs):
            raise FileNotFoundError("nvidia-smi")

        monkeypatch.setattr(env_mod, "run", missing)
        env = collect_environment(device="mps")
        assert env["device"] == "mps"
        assert "device" not in env["unknown"]

    def test_no_device_reported_is_unknown_with_reason(self, monkeypatch):
        # GPU present and torch installed in the method interpreter: the
        # inference cannot know whether the method used the GPU or the CPU.
        monkeypatch.setattr(env_mod, "run", _fake_env_run)
        env = collect_environment(method_python="/method/venv/bin/python")
        assert env["device"] == env_mod.UNKNOWN
        assert "device" in env["unknown"]


class TestMethodInterpreter:
    def test_probe_reports_torch_and_bm3d(self, monkeypatch):
        payload = {"python": "3.11.9", "torch": "2.3.0", "bm3d": None}

        def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(
                args=[], returncode=0, stdout=json.dumps(payload) + "\n", stderr=""
            )

        monkeypatch.setattr(env_mod, "run", fake_run)
        env = collect_environment(method_python="/method/venv/bin/python")
        assert env["method_python_version"] == "3.11.9"
        assert env["method_torch"] == "2.3.0"
        assert env["method_bm3d"] == "none"

    def test_probe_failure_is_unknown(self, monkeypatch):
        def broken(cmd, **kwargs):
            return subprocess.CompletedProcess(args=[], returncode=1, stdout="", stderr="not found")

        monkeypatch.setattr(env_mod, "run", broken)
        env = collect_environment(method_python="/missing/python")
        assert env["method_python_version"] == env_mod.UNKNOWN
        assert env["method_torch"] == env_mod.UNKNOWN
        assert "method_python_version" in env["unknown"]

    def test_probe_invalid_json_shape_is_unknown(self, monkeypatch):
        def bad_json(cmd, **kwargs):
            return subprocess.CompletedProcess(args=[], returncode=0, stdout="123\n", stderr="")

        monkeypatch.setattr(env_mod, "run", bad_json)
        env = collect_environment(method_python="/bad/python")
        assert env["method_python_version"] == env_mod.UNKNOWN
        assert "method_python_version" in env["unknown"]


class TestReportCarriesBlock:
    def test_classic_report(self, fake_modules, fake_dataset, tmp_path, monkeypatch):
        monkeypatch.setattr(env_mod, "run", fake_nvidia_smi)
        seen = {}
        real_collect = collect_environment

        def spy_collect(**kw):
            seen.update(kw)
            return real_collect(**kw)

        monkeypatch.setattr(bench_mod, "collect_environment", spy_collect)

        report = run_benchmark("fake", fake_dataset, output_dir=tmp_path / "out")

        assert seen["method_python"] is None
        assert set(report["environment"]) == EXPECTED_KEYS
        assert report["environment"]["device"] == "cuda:0"
        assert "device" not in report["environment"]["unknown"]
        # existing fields keep their names and meaning
        assert report["algorithm"] == "fake"
        assert report["n_patches"] == 1
        assert {"runs", "summary", "discovered_methods", "data_dir", "module"} <= set(report)
        assert report["summary"]["n_ok"] == 1

    def test_classic_report_without_device_keeps_unknown(
        self, fake_modules, fake_dataset, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(env_mod, "run", _fake_env_run)
        pkg_main = fake_modules / "astro_denoise_fake" / "__main__.py"
        pkg_main.write_text(pkg_main.read_text().replace(', "device": "cuda:0"', ""))
        seen = {}
        real_collect = collect_environment

        def spy_collect(**kw):
            seen.update(kw)
            return real_collect(**kw)

        monkeypatch.setattr(bench_mod, "collect_environment", spy_collect)

        report = run_benchmark(
            "fake", fake_dataset, output_dir=tmp_path / "out", python=sys.executable
        )

        assert seen["method_python"] == sys.executable
        assert report["environment"]["method_python_version"] == "3.11.9"
        assert report["environment"]["method_torch"] == "2.3.0"
        assert report["environment"]["device"] == env_mod.UNKNOWN
        assert "device" in report["environment"]["unknown"]

    def test_curated_report(self, fake_modules, tmp_path, monkeypatch):
        monkeypatch.setattr(env_mod, "run", _fake_env_run)
        seen = {}
        real_collect = collect_environment

        def spy_collect(**kw):
            seen.update(kw)
            return real_collect(**kw)

        monkeypatch.setattr(bench_mod, "collect_environment", spy_collect)
        truth = tmp_path / "truth.parquet"
        truth.write_text("")
        region_path = tmp_path / "region.fits"
        fits.PrimaryHDU(np.ones((8, 8), dtype=np.float32)).writeto(region_path)
        manifest = {
            "regions": [
                {"id": "r0", "band": "z", "tract": 1, "path": str(region_path), "truth": str(truth)}
            ]
        }

        report = bench_mod.run_curated_benchmark(
            manifest,
            "fake",
            tmp_path / "curated",
            options=CuratedOptions(method_python=sys.executable, metrics_python=sys.executable),
        )

        assert seen["method_python"] == sys.executable
        assert set(report["environment"]) == EXPECTED_KEYS
        assert report["environment"]["method_python_version"] == "3.11.9"
        assert report["environment"]["device"] == "cuda:0"
        assert "device" not in report["environment"]["unknown"]
        assert report["n_regions"] == 1
        for key in CURATED_METRIC_KEYS:
            assert f"mean_{key}" in report["summary"]
