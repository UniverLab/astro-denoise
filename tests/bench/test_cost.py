"""Tests for cost accounting: compute vs process time, throughput, repeats."""

import sys
import textwrap

import numpy as np
import pytest
from astropy.io import fits

from astro_denoise.bench.__main__ import main
from astro_denoise.bench.bench import (
    CuratedOptions,
    run_benchmark,
    run_curated_benchmark,
    summarize,
    summarize_curated,
)
from astro_denoise.bench.cost import (
    COST_KEYS,
    add_summary_cost_spread,
    aggregate_classic_throughput,
    aggregate_repetitions,
    build_cost_fields,
    compute_throughput_mpix,
    extract_compute_time,
    image_pixel_count,
    summarize_series,
)


def write_fits(path, shape=(16, 16)):
    fits.PrimaryHDU(np.zeros(shape, dtype=np.float32)).writeto(path)


class TestCostUnits:
    def test_image_pixel_count(self, tmp_path):
        write_fits(tmp_path / "img.fits", shape=(16, 16))
        assert image_pixel_count(tmp_path / "img.fits") == 256

    def test_extract_compute_time(self):
        assert extract_compute_time({"elapsed_s": 1.5}) == 1.5
        assert extract_compute_time({"elapsed_s": "2.5"}) == 2.5
        assert extract_compute_time({}) is None
        assert extract_compute_time({"elapsed_s": None}) is None
        assert extract_compute_time({"elapsed_s": True}) is None
        assert extract_compute_time({"elapsed_s": -0.5}) is None
        assert extract_compute_time({"elapsed_s": float("nan")}) is None
        assert extract_compute_time({"elapsed_s": "junk"}) is None
        assert extract_compute_time(None) is None

    def test_compute_throughput_mpix(self):
        assert compute_throughput_mpix(2_000_000, 4.0) == 0.5
        assert compute_throughput_mpix(1_000_000, 0.25) == 4.0
        assert compute_throughput_mpix(0, 1.0) is None
        assert compute_throughput_mpix(100, 0) is None
        assert compute_throughput_mpix(100, None) is None
        assert compute_throughput_mpix(None, 1.0) is None

    def test_build_cost_fields(self):
        fields = build_cost_fields(2_000_000, 4.0, 2.0, rss=123.4)
        assert fields["wall_time_s"] == 4.0
        assert fields["compute_time_s"] == 2.0
        assert fields["peak_rss_mb"] == 123.4
        assert fields["throughput_process_mpix_per_s"] == 0.5
        assert fields["throughput_compute_mpix_per_s"] == 1.0
        assert fields["compute_time_available"] is True
        assert fields["n_pixels"] == 2_000_000

    def test_build_cost_fields_without_compute(self):
        fields = build_cost_fields(1_000_000, 2.0, None)
        assert fields["compute_time_s"] is None
        assert fields["throughput_compute_mpix_per_s"] is None
        assert fields["compute_time_available"] is False


class TestSummarizeSeries:
    def test_empty(self):
        assert summarize_series([]) == {"median": None, "min": None, "max": None, "n": 0}
        assert summarize_series([None, float("nan")])["n"] == 0

    def test_median_min_max(self):
        stats = summarize_series([3.0, 1.0, 2.0, None])
        assert stats == {"median": 2.0, "min": 1.0, "max": 3.0, "n": 3}

    def test_decimals(self):
        stats = summarize_series([0.123456789], dec=6)
        assert stats["median"] == 0.123457
        assert summarize_series([0.123456789])["median"] == 0.1235


class TestAggregateRepetitions:
    def _rep(self, wall, compute, rss=100.0):
        return build_cost_fields(1_000_000, wall, compute, rss=rss)

    def test_medians_and_summary(self):
        reps = [self._rep(4.0, 2.0), self._rep(2.0, 1.0), self._rep(6.0, 3.0)]
        medians, summary = aggregate_repetitions(reps)
        assert medians["wall_time_s"] == 4.0
        assert medians["compute_time_s"] == 2.0
        assert medians["throughput_process_mpix_per_s"] == 0.25
        assert summary["wall_time_s"] == {
            "median": 4.0,
            "min": 2.0,
            "max": 6.0,
            "n": 3,
        }
        assert summary["compute_time_available"] is True

    def test_compute_unavailable(self):
        reps = [self._rep(1.0, None), self._rep(2.0, None)]
        medians, summary = aggregate_repetitions(reps)
        assert medians["compute_time_s"] is None
        assert summary["compute_time_s"]["n"] == 0
        assert summary["compute_time_available"] is False

    def test_cold_repetition_excluded(self):
        cold = {**self._rep(10.0, 5.0), "cold": True}
        warm = [
            {**self._rep(2.0, 1.0), "cold": False},
            {**self._rep(3.0, 1.5), "cold": False},
        ]
        medians, summary = aggregate_repetitions([cold, *warm])
        assert medians["wall_time_s"] == 2.5
        assert medians["compute_time_s"] == 1.25
        assert summary["wall_time_s"] == {"median": 2.5, "min": 2.0, "max": 3.0, "n": 2}

    def test_only_cold_falls_back_to_all_reps(self):
        cold = {**self._rep(10.0, 5.0), "cold": True}
        medians, summary = aggregate_repetitions([cold])
        assert medians["wall_time_s"] == 10.0
        assert summary["wall_time_s"]["n"] == 1


class TestAddSummaryCostSpread:
    def test_pools_warm_repetitions(self):
        out = {}
        ok = [
            {
                "repetitions": [
                    {"wall_time_s": 1.0, "compute_time_s": 0.5, "cold": True},
                    {"wall_time_s": 3.0, "compute_time_s": 1.5},
                ]
            },
            {
                "repetitions": [
                    {"wall_time_s": 2.0, "compute_time_s": 1.0, "cold": True},
                    {"wall_time_s": 4.0, "compute_time_s": 2.0},
                ]
            },
        ]
        add_summary_cost_spread(out, ok, ("wall_time_s", "compute_time_s"))
        assert out["median_wall_time_s"] == 3.5
        assert out["min_wall_time_s"] == 3.0
        assert out["max_wall_time_s"] == 4.0
        assert out["median_compute_time_s"] == 1.75
        assert out["warm_repetitions_available"] is True
        assert "warm_repetitions_note" not in out
        # the cold runs are kept, pooled separately
        assert out["cold"]["wall_time_s"] == {"median": 1.5, "min": 1.0, "max": 2.0, "n": 2}

    def test_only_cold_reports_no_warm(self):
        out = {}
        ok = [{"repetitions": [{"wall_time_s": 9.0, "cold": True}]}]
        add_summary_cost_spread(out, ok, ("wall_time_s",))
        assert out["warm_repetitions_available"] is False
        assert out["warm_repetitions_note"] == "no warm repetition"
        assert "median_wall_time_s" not in out
        assert out["cold"]["wall_time_s"]["max"] == 9.0

    def test_no_repetitions_says_no_warm(self):
        out = {}
        add_summary_cost_spread(out, [{"wall_time_s": 1.0}], COST_KEYS)
        assert out == {
            "warm_repetitions_available": False,
            "warm_repetitions_note": "no warm repetition",
        }

    def test_empty_ok_is_noop(self):
        out = {}
        add_summary_cost_spread(out, [], COST_KEYS)
        assert out == {}


class TestAggregateClassicThroughput:
    def test_hand_computed(self):
        ok = [
            {
                "n_pixels": 2_000_000,
                "wall_time_s": 4.0,
                "method_meta": {"elapsed_s": 2.0},
            },
            {
                "n_pixels": 2_000_000,
                "wall_time_s": 2.0,
                "method_meta": {"elapsed_s": 1.0},
            },
        ]
        result = aggregate_classic_throughput(ok)
        # 4 MPix total / 6 s wall = 0.666667 MPix/s; / 3 s compute = 1.333333
        assert result["throughput_process_mpix_per_s"] == 0.666667
        assert result["throughput_compute_mpix_per_s"] == 1.333333
        assert result["compute_time_available"] is True

    def test_no_compute_time(self):
        ok = [{"n_pixels": 1_000_000, "wall_time_s": 2.0, "method_meta": {}}]
        result = aggregate_classic_throughput(ok)
        assert result["throughput_process_mpix_per_s"] == 0.5
        assert result["throughput_compute_mpix_per_s"] is None
        assert result["compute_time_available"] is False

    def test_repeated_run_uses_warm_compute_median(self):
        ok = [
            {
                "n_pixels": 1_000_000,
                "wall_time_s": 2.0,
                # last status belongs to the last (warm) repetition, but the
                # repeated per-run field is the warm median in cost_summary.
                "method_meta": {"elapsed_s": 99.0},
                "cost_summary": {"compute_time_s": {"median": 2.0}},
            }
        ]
        result = aggregate_classic_throughput(ok)
        assert result["throughput_compute_mpix_per_s"] == 0.5
        assert result["compute_time_available"] is True


class TestSummarizeWithCosts:
    def test_classic_summary_cost_fields(self):
        runs = [
            {
                "status": "ok",
                "wall_time_s": 4.0,
                "n_pixels": 2_000_000,
                "method_meta": {"elapsed_s": 2.0},
                "metrics": {"psnr": 30.0},
            },
            {
                "status": "ok",
                "wall_time_s": 2.0,
                "n_pixels": 2_000_000,
                "method_meta": {"elapsed_s": 1.0},
                "metrics": {"psnr": 40.0},
            },
        ]
        summary = summarize(runs)
        assert summary["throughput_process_mpix_per_s"] == 0.666667
        assert summary["throughput_compute_mpix_per_s"] == 1.333333
        assert summary["compute_time_available"] is True
        # no repetitions -> no spread entries
        assert "median_wall_time_s" not in summary

    def test_classic_summary_repeat_spread(self):
        runs = [
            {
                "status": "ok",
                "wall_time_s": 2.0,
                "n_pixels": 1_000_000,
                "method_meta": {"elapsed_s": 1.0},
                "repetitions": [
                    {"wall_time_s": 30.0, "cold": True},
                    {"wall_time_s": 2.0},
                    {"wall_time_s": 4.0},
                ],
            }
        ]
        summary = summarize(runs)
        assert summary["warm_repetitions_available"] is True
        assert summary["median_wall_time_s"] == 3.0
        assert summary["min_wall_time_s"] == 2.0
        assert summary["max_wall_time_s"] == 4.0
        assert summary["cold"]["wall_time_s"] == {
            "median": 30.0,
            "min": 30.0,
            "max": 30.0,
            "n": 1,
        }


class TestSummarizeCuratedCosts:
    def _region(self, band, wall_median, reps, compute_median=None):
        return {
            "status": "ok",
            "band": band,
            "wall_time_s": wall_median,
            "compute_time_s": compute_median,
            "peak_rss_mb": 100.0,
            "throughput_process_mpix_per_s": 0.5,
            "throughput_compute_mpix_per_s": 1.0,
            "n_pixels": 1_000_000,
            "metrics": {"completeness": 0.8},
            "repetitions": reps,
        }

    def _rep(self, wall, compute):
        return {"wall_time_s": wall, "compute_time_s": compute}

    def test_hand_computed_spread(self):
        runs = [
            self._region(
                "z",
                2.0,
                [self._rep(1.0, 0.5), self._rep(2.0, 1.0), self._rep(3.0, 1.5)],
                compute_median=1.0,
            ),
            self._region(
                "r",
                4.0,
                [self._rep(3.0, None), self._rep(4.0, None), self._rep(5.0, None)],
            ),
        ]
        summary = summarize_curated(runs)
        # region-level medians feed the mean/std
        assert summary["mean_wall_time_s"] == pytest.approx(3.0)
        assert summary["n_wall_time_s"] == 2
        # pooled repetition spread
        assert summary["median_wall_time_s"] == pytest.approx(3.0)
        assert summary["min_wall_time_s"] == pytest.approx(1.0)
        assert summary["max_wall_time_s"] == pytest.approx(5.0)
        # compute time only finite for band z
        assert summary["mean_compute_time_s"] == pytest.approx(1.0)
        assert summary["n_compute_time_s"] == 1
        assert summary["compute_time_available"] is True
        assert summary["median_compute_time_s"] == pytest.approx(1.0)
        assert summary["min_compute_time_s"] == pytest.approx(0.5)
        assert summary["max_compute_time_s"] == pytest.approx(1.5)
        # per-band blocks get their own spread
        z = summary["per_band"]["z"]
        assert z["median_wall_time_s"] == pytest.approx(2.0)
        assert z["min_wall_time_s"] == pytest.approx(1.0)
        assert z["max_wall_time_s"] == pytest.approx(3.0)
        r = summary["per_band"]["r"]
        assert r["compute_time_available"] is False
        assert r["n_compute_time_s"] == 0


FAKE_METHOD_ELAPSED = """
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
    print(json.dumps({"algorithm": "fake", "version": "0", "status": "ok", "elapsed_s": 0.05}))

main()
"""

FAKE_METHOD_PLAIN = """
import json, sys
from astropy.io import fits
import numpy as np

def main():
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    with fits.open(args["--input"]) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header
    fits.PrimaryHDU(data=data, header=header).writeto(args["--output"], overwrite=True)
    print(json.dumps({"algorithm": "fake", "version": "0", "status": "ok"}))

main()
"""

# The first invocation sleeps a full second (a cold cache), the warm ones do
# not, so a summary that pools the cold run is visibly wrong.
FAKE_METHOD_COLD_FIRST = """
import json, sys, time
from pathlib import Path
from astropy.io import fits
import numpy as np

def main():
    args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
    marker = Path(__file__).with_name("cold_run.marker")
    if not marker.exists():
        marker.write_text("already cold")
        time.sleep(1.0)
    with fits.open(args["--input"]) as hdul:
        data = np.asarray(hdul[0].data, dtype=np.float32)
        header = hdul[0].header
    fits.PrimaryHDU(data=data, header=header).writeto(args["--output"], overwrite=True)
    print(json.dumps({"algorithm": "fake", "version": "0", "status": "ok", "elapsed_s": 0.05}))

main()
"""


@pytest.fixture
def fake_cost_modules(tmp_path, monkeypatch):
    """Fake method modules: one reporting elapsed_s, one not, one cold-start."""
    root = tmp_path / "modules"
    for name, body in (
        ("astro_denoise_timed", FAKE_METHOD_ELAPSED),
        ("astro_denoise_plain", FAKE_METHOD_PLAIN),
        ("astro_denoise_coldfirst", FAKE_METHOD_COLD_FIRST),
    ):
        pkg = root / name.replace(".", "/")
        pkg.mkdir(parents=True)
        (pkg / "__init__.py").write_text("")
        (pkg / "__main__.py").write_text(textwrap.dedent(body))
    monkeypatch.setenv("PYTHONPATH", str(root))
    return root


def _manifest(tmp_path, band="z"):
    region_path = tmp_path / "region.fits"
    write_fits(region_path, shape=(16, 16))
    return {
        "regions": [
            {
                "id": "t1-p0-z-r0",
                "band": band,
                "tract": 1,
                "path": str(region_path),
                "truth": None,
            }
        ]
    }


class TestCuratedRepeats:
    def test_repeats_three_reports_spread(self, tmp_path, fake_cost_modules):
        manifest = _manifest(tmp_path)
        report = run_curated_benchmark(
            manifest,
            "timed",
            tmp_path / "out",
            options=CuratedOptions(
                method_python=sys.executable, metrics_python=sys.executable, repeats=3
            ),
        )
        assert report["repeats"] == 3
        run = report["runs"][0]
        assert run["n_pixels"] == 256
        assert [r["repeat"] for r in run["repetitions"]] == [1, 2, 3]
        assert [r["cold"] for r in run["repetitions"]] == [True, False, False]
        for rep in run["repetitions"]:
            assert rep["compute_time_s"] == pytest.approx(0.05)
            assert rep["wall_time_s"] > 0
            # 256 px / 1e6 / 0.05 s = 0.00512 MPix/s
            assert rep["throughput_compute_mpix_per_s"] == pytest.approx(0.00512)
        assert run["cost_summary"]["compute_time_s"]["n"] == 2
        wall_stats = run["cost_summary"]["wall_time_s"]
        assert wall_stats["min"] <= wall_stats["max"]
        assert run["compute_time_available"] is True
        summary = report["summary"]
        assert summary["median_wall_time_s"] is not None
        assert summary["min_wall_time_s"] is not None
        assert summary["max_wall_time_s"] is not None
        assert summary["warm_repetitions_available"] is True
        assert summary["compute_time_available"] is True

    def test_cold_repetition_kept_out_of_summary(self, tmp_path, fake_cost_modules):
        manifest = _manifest(tmp_path)
        report = run_curated_benchmark(
            manifest,
            "coldfirst",
            tmp_path / "out",
            options=CuratedOptions(
                method_python=sys.executable, metrics_python=sys.executable, repeats=3
            ),
        )
        reps = report["runs"][0]["repetitions"]
        assert [r["cold"] for r in reps] == [True, False, False]
        warm = [r["wall_time_s"] for r in reps[1:]]
        summary = report["summary"]
        assert summary["warm_repetitions_available"] is True
        assert summary["median_wall_time_s"] == round(float(np.median(warm)), 4)
        assert summary["min_wall_time_s"] == pytest.approx(min(warm))
        assert summary["max_wall_time_s"] == pytest.approx(max(warm))
        # the cold run is not lost: it keeps its repeat record and its own block
        assert reps[0]["wall_time_s"] == max(r["wall_time_s"] for r in reps)
        cold = summary["cold"]["wall_time_s"]
        assert cold["median"] == pytest.approx(reps[0]["wall_time_s"])
        assert cold["min"] == pytest.approx(reps[0]["wall_time_s"])
        assert cold["n"] == 1
        assert cold["max"] > summary["max_wall_time_s"]

    def test_single_repeat_keeps_flat_fields(self, tmp_path, fake_cost_modules):
        manifest = _manifest(tmp_path)
        report = run_curated_benchmark(
            manifest,
            "timed",
            tmp_path / "out",
            options=CuratedOptions(method_python=sys.executable, metrics_python=sys.executable),
        )
        assert report["repeats"] == 1
        run = report["runs"][0]
        assert "repetitions" not in run
        assert "cost_summary" not in run
        assert run["compute_time_s"] == pytest.approx(0.05)
        assert run["compute_time_available"] is True
        assert run["wall_time_s"] > 0
        assert "peak_rss_mb" in run
        summary = report["summary"]
        assert summary["warm_repetitions_available"] is False
        assert summary["warm_repetitions_note"] == "no warm repetition"
        assert "cold" not in summary
        assert "median_wall_time_s" not in summary

    def test_missing_elapsed_reports_unavailable(self, tmp_path, fake_cost_modules):
        manifest = _manifest(tmp_path)
        report = run_curated_benchmark(
            manifest,
            "plain",
            tmp_path / "out",
            options=CuratedOptions(
                method_python=sys.executable, metrics_python=sys.executable, repeats=2
            ),
        )
        run = report["runs"][0]
        assert run["compute_time_s"] is None
        assert run["compute_time_available"] is False
        assert run["wall_time_s"] > 0
        assert "peak_rss_mb" in run
        assert run["throughput_process_mpix_per_s"] is not None
        assert run["throughput_compute_mpix_per_s"] is None
        assert report["summary"]["compute_time_available"] is False
        assert report["summary"]["n_compute_time_s"] == 0

    def test_repeats_zero_rejected(self, tmp_path, fake_cost_modules):
        manifest = _manifest(tmp_path)
        with pytest.raises(ValueError, match="repeats"):
            run_curated_benchmark(
                manifest,
                "timed",
                tmp_path / "out",
                options=CuratedOptions(
                    method_python=sys.executable,
                    metrics_python=sys.executable,
                    repeats=0,
                ),
            )


class TestClassicRepeats:
    @pytest.fixture
    def data_dir(self, tmp_path):
        write_fits(tmp_path / "a_noisy.fits")
        return tmp_path

    def test_classic_repeats_three(self, data_dir, fake_cost_modules):
        report = run_benchmark(
            "timed",
            data_dir,
            output_dir=data_dir / "out",
            python=sys.executable,
            repeats=3,
        )
        assert report["repeats"] == 3
        run = report["runs"][0]
        assert run["n_pixels"] == 256
        assert len(run["repetitions"]) == 3
        assert run["repetitions"][0]["cold"] is True
        assert run["repetitions"][1]["cold"] is False
        assert run["cost_summary"]["wall_time_s"]["n"] == 2
        # N>1 classic keeps the N=1 flat shape (throughputs only, no
        # compute_time_s/peak_rss_mb medians); detail lives in cost_summary.
        assert "compute_time_s" not in run
        assert "peak_rss_mb" not in run
        summary = report["summary"]
        assert summary["median_wall_time_s"] is not None
        assert summary["min_wall_time_s"] is not None
        assert summary["max_wall_time_s"] is not None
        assert summary["warm_repetitions_available"] is True
        assert summary["throughput_process_mpix_per_s"] is not None
        assert summary["throughput_compute_mpix_per_s"] is not None
        assert summary["compute_time_available"] is True

    def test_classic_summary_excludes_cold_repetition(self, data_dir, fake_cost_modules):
        report = run_benchmark(
            "coldfirst",
            data_dir,
            output_dir=data_dir / "out",
            python=sys.executable,
            repeats=3,
        )
        reps = report["runs"][0]["repetitions"]
        assert [r["cold"] for r in reps] == [True, False, False]
        warm = [r["wall_time_s"] for r in reps[1:]]
        summary = report["summary"]
        assert summary["warm_repetitions_available"] is True
        assert summary["min_wall_time_s"] == pytest.approx(min(warm))
        assert summary["max_wall_time_s"] == pytest.approx(max(warm))
        assert summary["median_wall_time_s"] == round(float(np.median(warm)), 4)
        assert reps[0]["wall_time_s"] == max(r["wall_time_s"] for r in reps)
        cold = summary["cold"]["wall_time_s"]
        assert cold["median"] == pytest.approx(reps[0]["wall_time_s"])
        assert cold["max"] > summary["max_wall_time_s"]

    def test_classic_single_repeat(self, data_dir, fake_cost_modules):
        report = run_benchmark(
            "timed",
            data_dir,
            output_dir=data_dir / "out",
            python=sys.executable,
        )
        assert report["repeats"] == 1
        run = report["runs"][0]
        assert "repetitions" not in run
        assert "cost_summary" not in run
        assert run["n_pixels"] == 256
        assert run["wall_time_s"] > 0
        assert run["throughput_process_mpix_per_s"] is not None
        summary = report["summary"]
        assert summary["warm_repetitions_available"] is False
        assert summary["warm_repetitions_note"] == "no warm repetition"
        assert "cold" not in summary
        assert "median_wall_time_s" not in summary

    def test_classic_no_elapsed_unavailable(self, data_dir, fake_cost_modules):
        report = run_benchmark(
            "plain",
            data_dir,
            output_dir=data_dir / "out",
            python=sys.executable,
        )
        summary = report["summary"]
        assert summary["compute_time_available"] is False
        assert summary["throughput_compute_mpix_per_s"] is None
        assert summary["throughput_process_mpix_per_s"] is not None

    def test_classic_repeats_zero_rejected(self, data_dir, fake_cost_modules):
        with pytest.raises(ValueError, match="repeats"):
            run_benchmark("timed", data_dir, repeats=0)

    def test_cli_repeats_zero_is_usage_error(self, data_dir, capsys):
        with pytest.raises(SystemExit) as excinfo:
            main(["--algo", "timed", "--data-dir", str(data_dir), "--repeats", "0"])
        assert excinfo.value.code == 2
