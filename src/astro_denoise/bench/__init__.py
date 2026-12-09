"""astro-denoise-bench: orchestrator for the astro-denoise benchmark ecosystem."""

__version__ = "0.6.0"

from .bench import (
    CuratedOptions,
    MetricsOptions,
    discover_methods,
    run_benchmark,
    run_curated_benchmark,
)
from .dc2 import curate, load_manifest
from .environment import collect_environment

__all__ = [
    "CuratedOptions",
    "MetricsOptions",
    "collect_environment",
    "discover_methods",
    "run_benchmark",
    "run_curated_benchmark",
    "curate",
    "load_manifest",
    "__version__",
]
