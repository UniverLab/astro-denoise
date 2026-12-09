"""Benchmark orchestrator for astro-denoise method modules.

Responsibilities:

* **Discovery** — find installed algorithm modules through the
  ``astro_denoise.methods`` entry-point group (packages named
  ``astro-denoise-*`` register their ``DenoiseMethod`` there).
* **Execution** — run one algorithm over every FITS patch in a data
  directory. Methods are invoked as isolated subprocesses through the
  standard CLI protocol (``python -m astro_denoise_<algo> --input ...
  --output ... --config ...``), so each module keeps its own venv; if
  the module is importable in-process (entry point available), it can
  also run in-process.
* **Evaluation** — compute image-quality metrics against the clean
  reference patch when one exists. Uses ``astro_denoise.metrics`` when
  importable, otherwise a built-in numpy PSNR / sky-sigma fallback.
* **Reporting** — consolidate per-patch timing and metrics into a
  comparative JSON report.

Dataset layout: ``<data-dir>/*_noisy.fits`` patches, each optionally
paired with ``<name>_clean.fits``. Plain ``*.fits`` files (no suffix
convention) are treated as noisy patches without reference.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from importlib.metadata import entry_points
from pathlib import Path

import numpy as np
from astropy.io import fits

from .cost import (
    CLASSIC_KEYS,
    COST_KEYS,
    add_summary_cost_spread,
    aggregate_classic_throughput,
    aggregate_repetitions,
    build_cost_fields,
    extract_compute_time,
    image_pixel_count,
)
from .environment import collect_environment

ENTRY_POINT_GROUP = "astro_denoise.methods"


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def discover_methods():
    """Map algorithm name -> entry point for installed astro-denoise modules."""
    return {ep.name: ep for ep in entry_points(group=ENTRY_POINT_GROUP)}


# ---------------------------------------------------------------------------
# dataset
# ---------------------------------------------------------------------------


def collect_patches(data_dir):
    """Return (noisy_path, clean_path_or_None) pairs found in ``data_dir``."""
    data_dir = Path(data_dir)
    pairs = []
    for noisy in sorted(data_dir.glob("*_noisy.fits")):
        clean = noisy.with_name(noisy.name.replace("_noisy.fits", "_clean.fits"))
        pairs.append((noisy, clean if clean.exists() else None))
    if not pairs:
        already = {p for p, _ in pairs}
        for path in sorted(data_dir.glob("*.fits")):
            if path not in already and not path.name.endswith("_clean.fits"):
                pairs.append((path, None))
    return pairs


def load_image(path):
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and np.asarray(hdu.data).ndim == 2:
                return np.asarray(hdu.data, dtype=np.float64)
    raise ValueError(f"{path}: no 2-D image HDU found")


# ---------------------------------------------------------------------------
# metrics (astro_denoise.metrics when available, numpy fallback otherwise)
# ---------------------------------------------------------------------------


def _fallback_psnr(original, denoised):
    mse = float(np.mean((original - denoised) ** 2))
    if mse == 0:
        return float("inf")
    rng = float(np.max(original) - np.min(original)) or 1.0
    return 10.0 * np.log10(rng**2 / mse)


def _fallback_sky_sigma(image):
    data = image[np.isfinite(image)]
    for _ in range(5):  # simple 3-sigma clipping
        mean, std = float(np.mean(data)), float(np.std(data))
        kept = data[np.abs(data - mean) < 3.0 * std]
        if len(kept) == len(data):
            break
        data = kept
    return float(np.std(data))


def evaluate_patch(denoised, clean):
    """Metrics for one denoised patch; richer if astro_denoise.metrics exists."""
    try:
        from astro_denoise.metrics import psnr, sky_sigma, ssim

        metrics = {"sky_sigma": sky_sigma(denoised)}
        if clean is not None:
            metrics["psnr"] = psnr(clean, denoised)
            metrics["ssim"] = ssim(clean, denoised)
        return metrics
    except ImportError:
        metrics = {"sky_sigma": _fallback_sky_sigma(denoised)}
        if clean is not None:
            metrics["psnr"] = _fallback_psnr(clean, denoised)
        return metrics


# ---------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------


_GNU_TIME = "/usr/bin/time"


def _run_json_subprocess(cmd, timeout, label):
    """Run a protocol subprocess and parse its stdout JSON status line.

    When GNU time is available the command is wrapped to record the
    child's peak RSS, attached to the status as ``peak_rss_mb``.
    """
    import os
    import tempfile

    mem_path = None
    if os.path.exists(_GNU_TIME):
        fd, mem_path = tempfile.mkstemp(suffix=".rss")
        os.close(fd)
        cmd = [_GNU_TIME, "-f", "%M", "-o", mem_path, *cmd]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        peak_rss_mb = None
        if mem_path is not None:
            raw = Path(mem_path).read_text().strip().splitlines()
            if raw and raw[-1].isdigit():
                peak_rss_mb = round(int(raw[-1]) / 1024, 1)
    finally:
        if mem_path is not None:
            Path(mem_path).unlink(missing_ok=True)

    if proc.returncode != 0:
        detail = proc.stdout.strip() or proc.stderr.strip()[-400:]
        raise RuntimeError(f"{label} failed (rc={proc.returncode}): {detail}")
    for line in reversed(proc.stdout.strip().splitlines()):
        try:
            status = json.loads(line)
        except json.JSONDecodeError:
            continue
        if peak_rss_mb is not None:
            status["peak_rss_mb"] = peak_rss_mb
        return status
    raise RuntimeError(f"{label} produced no JSON status on stdout")


def run_method_subprocess(algo, noisy, output, config=None, python=None, timeout=3600):
    """Invoke a method module via the standard CLI protocol.

    ``python`` selects the interpreter (e.g. the module's own venv);
    defaults to the current one. Returns the parsed stdout JSON.
    """
    module = f"astro_denoise_{algo}"
    cmd = [python or sys.executable, "-m", module, "--input", str(noisy), "--output", str(output)]
    if config:
        cmd += ["--config", str(config)]
    return _run_json_subprocess(cmd, timeout, module)


@dataclass(frozen=True)
class MetricsOptions:
    """Options forwarded to the metrics CLI (defaults are the science)."""

    python: str | None = None
    band: str | None = None
    mag_limit: float | dict[str, float] | None = None
    thresh: float = 1.5
    radius: float = 2.0
    thresh_sweep: str | None = None
    thresh_image: str | Path | None = None
    timeout: int = 3600


def run_metrics_subprocess(
    denoised,
    truth,
    output,
    options=MetricsOptions(),  # noqa: B008
):
    """Invoke the astro-denoise-metrics CLI on a denoised image.

    ``truth`` may be a FITS table or a DC2 Parquet catalog (then
    ``options.band`` selects the flux column). ``options.thresh_image``
    is the image whose background RMS scales ``options.thresh`` (pass the
    noisy input so the detection depth is comparable across methods).
    Returns the full results dict read back from the metrics JSON output
    file, with ``peak_rss_mb`` attached when measurable.
    """
    cmd = [
        options.python or sys.executable,
        "-m",
        "astro_denoise.metrics",
        "--input",
        str(denoised),
        "--truth",
        str(truth),
        "--output",
        str(output),
        "--thresh",
        str(options.thresh),
        "--radius",
        str(options.radius),
    ]
    if options.band:
        cmd += ["--band", options.band]
    if options.mag_limit is not None:
        cmd += ["--mag-limit", str(options.mag_limit)]
    if options.thresh_sweep:
        cmd += ["--thresh-sweep", options.thresh_sweep]
    if options.thresh_image is not None:
        cmd += ["--thresh-image", str(options.thresh_image)]
    status = _run_json_subprocess(cmd, options.timeout, "astro_denoise.metrics")
    results = json.loads(Path(output).read_text())
    if "peak_rss_mb" in status:
        results["peak_rss_mb"] = status["peak_rss_mb"]
    return results


def _attach_device(environment, runs):
    """Record the device the method reported, replacing the unknown placeholder."""
    for record in runs:
        device = record.get("device") or (record.get("method_meta") or {}).get("device")
        if record.get("status") == "ok" and device:
            _record_device(environment, device)
            return environment
    return environment


def _record_device(environment, device):
    """Put one method-reported device into the environment block."""
    environment["device"] = device
    environment.get("unknown", {}).pop("device", None)


def _execute_classic_once(algo, noisy_path, out_path, config, python):
    """Run the method subprocess once; return (status, wall_time_s)."""
    start = time.perf_counter()
    status = run_method_subprocess(algo, noisy_path, out_path, config=config, python=python)
    return status, round(time.perf_counter() - start, 4)


def _classic_cost_fields(n_px, repeats, algo, noisy_path, out_path, config, python):
    """Per-patch cost records plus the last status: one entry per repetition."""
    reps = []
    status = {}
    for index in range(1, repeats + 1):
        status, wall = _execute_classic_once(algo, noisy_path, out_path, config, python)
        reps.append(
            {
                "repeat": index,
                "cold": index == 1,
                **build_cost_fields(
                    n_px,
                    wall,
                    extract_compute_time(status),
                    status.get("peak_rss_mb"),
                ),
            }
        )
    return reps, status


def _merge_cost_fields(record, n_px, reps, keys=COST_KEYS):
    """Fold repetition cost records into a run record (medians when N > 1)."""
    if len(reps) == 1:
        record.update({key: reps[0][key] for key in (*keys, "compute_time_available")})
        record["n_pixels"] = n_px
    else:
        medians, summary = aggregate_repetitions(reps)
        record.update({key: medians[key] for key in keys})
        record["compute_time_available"] = summary["compute_time_available"]
        record["n_pixels"] = n_px
        record["repetitions"] = reps
        record["cost_summary"] = summary


def run_benchmark(
    algo, data_dir, output_dir=None, config=None, python=None, progress=None, repeats=1
):
    """Run ``algo`` over every patch in ``data_dir`` and gather metrics.

    Returns the full report dict. ``progress`` is an optional callback
    ``(index, total, patch_name)`` used by the CLI for display.
    ``repeats`` runs each patch N times; the first repetition is the cold
    run and the report carries median/min/max cost spread when N > 1.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    pairs = collect_patches(data_dir)
    if not pairs:
        raise FileNotFoundError(f"no FITS patches found in {data_dir}")
    environment = collect_environment(method_python=python)

    output_dir = Path(output_dir or Path(data_dir) / f"denoised_{algo}")
    output_dir.mkdir(parents=True, exist_ok=True)

    discovered = sorted(discover_methods())
    runs = []
    for index, (noisy_path, clean_path) in enumerate(pairs, start=1):
        if progress:
            progress(index, len(pairs), noisy_path.name)
        out_path = output_dir / noisy_path.name.replace("_noisy", "_denoised")
        record = {"patch": noisy_path.name, "output": str(out_path)}
        start = time.perf_counter()
        try:
            n_px = image_pixel_count(noisy_path)
            record["n_pixels"] = n_px
            reps, status = _classic_cost_fields(
                n_px, repeats, algo, noisy_path, out_path, config, python
            )
            _merge_cost_fields(record, n_px, reps, keys=CLASSIC_KEYS)
            record["status"] = status.get("status", "ok")
            record["method_meta"] = status
            clean = load_image(clean_path) if clean_path else None
            record["metrics"] = evaluate_patch(load_image(out_path), clean)
        except Exception as exc:
            record["wall_time_s"] = round(time.perf_counter() - start, 4)
            record["status"] = "error"
            record["error"] = str(exc)
        runs.append(record)

    return {
        "module": "astro-denoise-bench",
        "algorithm": algo,
        "data_dir": str(data_dir),
        "discovered_methods": discovered,
        "n_patches": len(pairs),
        "repeats": repeats,
        "environment": _attach_device(environment, runs),
        "runs": runs,
        "summary": summarize(runs),
    }


def summarize(runs):
    """Aggregate per-patch metrics into a comparative summary."""
    ok = [r for r in runs if r.get("status") == "ok"]
    summary = {
        "n_ok": len(ok),
        "n_failed": len(runs) - len(ok),
    }
    if ok:
        times = [r["wall_time_s"] for r in ok]
        summary["mean_wall_time_s"] = round(statistics.fmean(times), 4)
        summary["throughput_patches_per_s"] = (
            round(len(ok) / sum(times), 4) if sum(times) > 0 else None
        )
        for key in ("psnr", "ssim", "sky_sigma"):
            values = [
                r["metrics"][key]
                for r in ok
                if key in r.get("metrics", {}) and np.isfinite(r["metrics"][key])
            ]
            if values:
                summary[f"mean_{key}"] = round(statistics.fmean(values), 4)
        summary.update(aggregate_classic_throughput(ok))
        add_summary_cost_spread(summary, ok, CLASSIC_KEYS)
    return summary


# ---------------------------------------------------------------------------
# curated-manifest benchmark (real DC2 regions + metrics engine)
# ---------------------------------------------------------------------------

CURATED_METRIC_KEYS = (
    "completeness",
    "purity",
    "sky_sigma",
    "sharpness_sf",
    "flux_snr",
)


def parse_mag_limit(value):
    """Parse ``--mag-limit``: a single cut or a per-band mapping.

    ``"26"`` applies one AB magnitude cut to every band; ``"u:24.5,z:26"``
    cuts each band at its own depth, so completeness in shallow bands is
    not diluted by truth sources too faint to ever be detectable there.
    """
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    if ":" not in text:
        return float(text)
    limits = {}
    for part in text.split(","):
        band, _, mag = part.partition(":")
        if not band.strip() or not mag.strip():
            raise ValueError(f"invalid --mag-limit entry {part!r}; expected 'band:mag'")
        limits[band.strip()] = float(mag)
    return limits


def _mag_limit_for(mag_limit, band):
    """Resolve the magnitude cut for one band (scalar applies everywhere)."""
    if isinstance(mag_limit, dict):
        return mag_limit[band]
    return mag_limit


def discover_method_config(manifest_path, algo):
    """Per-method config shipped with a curated block, if any.

    A curated block may carry ``<algo>_config.json`` next to its manifest
    (e.g. ``bm3d_config.json`` with ``variance_hdu`` pointing at the
    VARIANCE HDU the curator writes into every region), so the method
    runs with the block's calibration by default. An explicit
    ``--config`` always takes precedence.
    """
    candidate = Path(manifest_path).parent / f"{algo}_config.json"
    return candidate if candidate.is_file() else None


def _stats_of(records, getter):
    """Mean, sample std and count of the finite values (std is None if n < 2)."""
    values = [v for v in (getter(r) for r in records) if v is not None and np.isfinite(v)]
    if not values:
        return None, None, 0
    mean = round(statistics.fmean(values), 4)
    std = round(statistics.stdev(values), 4) if len(values) > 1 else None
    return mean, std, len(values)


def summarize_curated(runs):
    """Aggregate per-region results overall and per band.

    Each ``mean_<key>`` comes with ``std_<key>`` (sample std across regions,
    None when fewer than two finite values) and ``n_<key>`` so that
    method-vs-method differences can be judged against region-to-region
    dispersion instead of bare means.
    """

    def put(out, key, records, getter):
        out[f"mean_{key}"], out[f"std_{key}"], out[f"n_{key}"] = _stats_of(records, getter)

    def block(records):
        ok = [r for r in records if r.get("status") == "ok"]
        out = {"n_ok": len(ok), "n_failed": len(records) - len(ok)}
        for key in COST_KEYS:
            put(out, key, ok, lambda r, k=key: r.get(k))
        out["compute_time_available"] = out["n_compute_time_s"] > 0
        for key in CURATED_METRIC_KEYS:
            put(out, key, ok, lambda r, k=key: r.get("metrics", {}).get(k))
        add_summary_cost_spread(out, ok, COST_KEYS)
        return out

    summary = block(runs)
    summary["per_band"] = {
        band: block([r for r in runs if r.get("band") == band])
        for band in sorted({r.get("band") for r in runs if r.get("band")})
    }
    return summary


@dataclass(frozen=True)
class CuratedOptions:
    """Options for ``run_curated_benchmark`` (defaults are the science)."""

    method_python: str | None = None
    metrics_python: str | None = None
    config: str | Path | None = None
    bands: list[str] | None = None
    tracts: list[int] | None = None
    mag_limit: float | dict[str, float] = 26.0
    thresh: float = 1.5
    previews: bool = False
    repeats: int = 1
    progress: Callable[[int, int, str], None] | None = None


def _execute_curated_once(region, algo, denoised_path, options):
    """Denoise one region once; return (status, wall_time_s)."""
    start = time.perf_counter()
    status = run_method_subprocess(
        algo, region["path"], denoised_path, config=options.config, python=options.method_python
    )
    return status, round(time.perf_counter() - start, 4)


def _curated_repetitions(region, algo, denoised_path, options):
    """Run the method ``options.repeats`` times; return (reps, last_status)."""
    reps = []
    status = {}
    n_px = image_pixel_count(region["path"])
    for index in range(1, options.repeats + 1):
        status, wall = _execute_curated_once(region, algo, denoised_path, options)
        reps.append(
            {
                "repeat": index,
                "cold": index == 1,
                **build_cost_fields(
                    n_px,
                    wall,
                    extract_compute_time(status),
                    status.get("peak_rss_mb"),
                ),
            }
        )
    return reps, status, n_px


def _evaluate_one_region(region, algo, out_dir, options):
    """Denoise, score and optionally preview a single curated region."""
    out_dir = Path(out_dir)
    denoised_path = out_dir / f"denoised_{algo}" / f"{region['id']}.fits"
    metrics_path = out_dir / f"metrics_{algo}" / f"{region['id']}.json"
    record = {
        "region": region["id"],
        "band": region["band"],
        "tract": region["tract"],
        "output": str(denoised_path),
    }
    start = time.perf_counter()
    try:
        reps, status, n_px = _curated_repetitions(region, algo, denoised_path, options)
        _merge_cost_fields(record, n_px, reps)
        record["status"] = status.get("status", "ok")
        record["device"] = status.get("device")

        if region.get("truth"):
            # threshold anchored to the noisy input's RMS so every
            # method is scored at the same absolute detection depth
            results = run_metrics_subprocess(
                denoised_path,
                region["truth"],
                metrics_path,
                options=MetricsOptions(
                    python=options.metrics_python,
                    band=region["band"],
                    mag_limit=_mag_limit_for(options.mag_limit, region["band"]),
                    thresh=options.thresh,
                    thresh_image=region["path"],
                ),
            )
            record["metrics"] = {
                key: results.get(key) for key in (*CURATED_METRIC_KEYS, "n_detected", "n_truth")
            }
            record["metrics_json"] = str(metrics_path)

        if options.previews:
            from .previews import render_preview

            preview_dir = out_dir / f"previews_{algo}"
            preview_dir.mkdir(parents=True, exist_ok=True)
            record["preview"] = render_preview(
                region["path"],
                denoised_path,
                preview_dir / f"{region['id']}.png",
                title=f"{region['id']} — {algo}",
            )
    except Exception as exc:
        record["wall_time_s"] = round(time.perf_counter() - start, 4)
        record["status"] = "error"
        record["error"] = str(exc)
    return record


def run_curated_benchmark(
    manifest,
    algo,
    out_dir,
    options=CuratedOptions(),  # noqa: B008
):
    """Benchmark ``algo`` over a curated DC2 region block.

    For every manifest region (optionally filtered by ``bands`` and/or
    ``tracts`` in ``options``): denoise via the method's CLI, evaluate
    against the region's truth catalog via the metrics CLI (projected by
    WCS, per band), and optionally render a before/after/residual PNG
    preview. Returns the consolidated report grouped overall and per band.

    ``tracts`` is how a learned method is scored without data leakage:
    evaluate only on tracts held out from its training split.

    ``mag_limit`` is a single AB magnitude cut or a ``{band: mag}``
    mapping (see ``parse_mag_limit``) so each band can be cut at its own
    depth; a mapping must cover every band selected for the run.
    """
    if options.repeats < 1:
        raise ValueError("repeats must be >= 1")

    regions = [
        r
        for r in manifest["regions"]
        if (not options.bands or r["band"] in options.bands)
        and (not options.tracts or r.get("tract") in options.tracts)
    ]
    if not regions:
        raise FileNotFoundError("manifest has no regions matching the band/tract filter")

    if isinstance(options.mag_limit, dict):
        missing = sorted({r["band"] for r in regions} - set(options.mag_limit))
        if missing:
            raise ValueError(f"--mag-limit has no entry for band(s): {', '.join(missing)}")

    environment = collect_environment(method_python=options.method_python)

    out_dir = Path(out_dir)
    for sub_dir in (f"denoised_{algo}", f"metrics_{algo}"):
        (out_dir / sub_dir).mkdir(parents=True, exist_ok=True)

    runs = []
    for index, region in enumerate(regions, start=1):
        if options.progress:
            options.progress(index, len(regions), region["id"])
        runs.append(_evaluate_one_region(region, algo, out_dir, options))

    return {
        "module": "astro-denoise-bench",
        "kind": "curated-benchmark",
        "algorithm": algo,
        "bands": sorted({r["band"] for r in regions}),
        "tracts": sorted({r["tract"] for r in regions}),
        "mag_limit": options.mag_limit,
        "thresh": options.thresh,
        "thresh_reference": "input",
        "config": str(options.config) if options.config else None,
        "n_regions": len(regions),
        "repeats": options.repeats,
        "environment": _attach_device(environment, runs),
        "runs": runs,
        "summary": summarize_curated(runs),
    }
