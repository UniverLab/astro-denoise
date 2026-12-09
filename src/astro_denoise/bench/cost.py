"""Cost accounting for benchmark runs: compute vs process time, throughput.

Separates what the algorithm itself costs (the method's self-reported
``elapsed_s``) from what launching its process costs (wall time measured by
the harness), expresses both as megapixels per second so regions of
different size compare, and summarizes repeated runs as median/min/max.
"""

from __future__ import annotations

import math
import statistics

from astropy.io import fits

COST_KEYS = (
    "wall_time_s",
    "compute_time_s",
    "peak_rss_mb",
    "throughput_process_mpix_per_s",
    "throughput_compute_mpix_per_s",
)
CLASSIC_KEYS = (COST_KEYS[0], COST_KEYS[3], COST_KEYS[4])


def image_pixel_count(path):
    """Pixel count of the first 2-D image HDU in a FITS file."""
    with fits.open(path) as hdul:
        for hdu in hdul:
            if hdu.data is not None and hdu.data.ndim == 2:
                return int(hdu.data.size)
    raise ValueError(f"{path}: no 2-D image HDU found")


def extract_compute_time(status):
    """The method's self-reported elapsed seconds, or None when absent/invalid."""
    value = (status or {}).get("elapsed_s")
    if value is None or isinstance(value, bool):
        return None
    try:
        elapsed = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(elapsed) or elapsed < 0:
        return None
    return elapsed


def compute_throughput_mpix(n_px, dt):
    """Megapixels per second for ``dt`` seconds over ``n_px`` pixels."""
    if n_px is None or dt is None:
        return None
    if not (math.isfinite(n_px) and math.isfinite(dt)) or n_px <= 0 or dt <= 0:
        return None
    return round((n_px / 1e6) / dt, 6)


def build_cost_fields(n_px, wall_s, comp_s, rss=None):
    """The per-run cost record: both times, RSS and both throughputs."""
    return {
        "wall_time_s": wall_s,
        "compute_time_s": comp_s,
        "peak_rss_mb": rss,
        "throughput_process_mpix_per_s": compute_throughput_mpix(n_px, wall_s),
        "throughput_compute_mpix_per_s": compute_throughput_mpix(n_px, comp_s),
        "compute_time_available": comp_s is not None,
        "n_pixels": n_px,
    }


def _decimals(key):
    return 6 if "throughput" in key else 4


def summarize_series(values, dec=4):
    """Median/min/max/n over the finite values; empty series -> all None."""
    finite = [v for v in values if v is not None and math.isfinite(v)]
    if not finite:
        return {"median": None, "min": None, "max": None, "n": 0}
    return {
        "median": round(statistics.median(finite), dec),
        "min": round(min(finite), dec),
        "max": round(max(finite), dec),
        "n": len(finite),
    }


def aggregate_repetitions(reps, keys=COST_KEYS):
    """Median cost fields plus a per-key summary over repetition records."""
    summary = {
        key: summarize_series([r.get(key) for r in reps], dec=_decimals(key)) for key in keys
    }
    medians = {key: summary[key]["median"] for key in keys}
    summary["compute_time_available"] = summary["compute_time_s"]["n"] > 0
    return medians, summary


def add_summary_cost_spread(out, ok, keys):
    """Pool every repetition of every ok run into median_/min_/max_ entries."""
    if not any("repetitions" in r for r in ok):
        return
    for key in keys:
        values = [rep.get(key) for r in ok for rep in r.get("repetitions", [])]
        stats = summarize_series(values, dec=_decimals(key))
        out[f"median_{key}"] = stats["median"]
        out[f"min_{key}"] = stats["min"]
        out[f"max_{key}"] = stats["max"]


def aggregate_classic_throughput(ok):
    """Aggregate classic-mode runs into process/compute megapixel throughput."""
    n_px = sum(r.get("n_pixels") or 0 for r in ok)
    wall = sum(r.get("wall_time_s") or 0 for r in ok)
    compute = sum(extract_compute_time(r.get("method_meta")) or 0 for r in ok)
    has_compute = any(extract_compute_time(r.get("method_meta")) is not None for r in ok)
    return {
        "throughput_process_mpix_per_s": (
            round((n_px / 1e6) / wall, 6) if n_px > 0 and wall > 0 else None
        ),
        "throughput_compute_mpix_per_s": (
            round((n_px / 1e6) / compute, 6) if n_px > 0 and compute > 0 else None
        ),
        "compute_time_available": has_compute,
    }
