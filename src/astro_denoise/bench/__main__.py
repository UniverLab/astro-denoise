"""CLI: orchestrate denoising benchmarks over DC2 data.

Usage:
    # classic patch-pair mode
    python -m astro_denoise.bench --algo bm3d --data-dir /path/to/data \
        --output report.json [--config config.json] [--python /venv/bin/python]

    # curate the heterogeneous DC2 region block
    python -m astro_denoise.bench --curate --coadd-root data/coadd-... \
        --truth-root data/truth_match --curated-out data/curated

    # benchmark over the curated block with the real metrics engine
    python -m astro_denoise.bench --algo bm3d --manifest data/curated/manifest.json \
        --metrics-python ../astro-denoise-metrics/.venv/bin/python \
        --python ../astro-denoise-bm3d/.venv/bin/python --previews

    python -m astro_denoise.bench --list    # show discovered method modules
    python -m astro_denoise.bench --tui     # interactive dashboard

    # render paper figures from completed reports (default: the three
    # t3829 reports under --curated-out)
    python -m astro_denoise.bench --figures --curated-out data/curated
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from . import __version__
from .bench import (
    CuratedOptions,
    discover_method_config,
    discover_methods,
    parse_mag_limit,
    run_benchmark,
    run_curated_benchmark,
)
from .dc2 import curate, load_manifest


def print_report(console, report):
    table = Table(title=f"astro-denoise-bench — {report['algorithm']}")
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("patches", str(report.get("n_patches", report.get("n_regions"))))
    for key, value in report["summary"].items():
        if key == "per_band":
            continue
        table.add_row(key, str(value))
    console.print(table)
    per_band = report["summary"].get("per_band")
    if per_band:
        band_table = Table(title="per band")
        band_table.add_column("band")
        for col in ("n_ok", "mean_completeness", "mean_purity", "mean_sky_sigma"):
            band_table.add_column(col, justify="right")
        for band, block in per_band.items():
            band_table.add_row(
                band,
                str(block.get("n_ok")),
                str(block.get("mean_completeness")),
                str(block.get("mean_purity")),
                str(block.get("mean_sky_sigma")),
            )
        console.print(band_table)


def emit(payload):
    payload.setdefault("module", "astro-denoise-bench")
    payload.setdefault("version", __version__)
    print(json.dumps(payload))


def _add_run_arguments(parser):
    parser.add_argument("--algo", help="Algorithm name (e.g. bm3d, unet)")
    parser.add_argument(
        "--data-dir", type=Path, help="Directory with *_noisy.fits / *_clean.fits patches"
    )
    parser.add_argument(
        "--manifest", type=Path, help="Curated-block manifest.json (alternative to --data-dir)"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("report.json"),
        help="Path of the JSON report (default: report.json)",
    )
    parser.add_argument(
        "--config", type=Path, default=None, help="Config JSON forwarded to the method module"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=None, help="Where to write denoised patches"
    )
    parser.add_argument(
        "--python",
        default=None,
        help="Interpreter used to invoke the method module "
        "(e.g. the module's own .venv/bin/python)",
    )
    parser.add_argument(
        "--metrics-python",
        default=None,
        help="Interpreter of the astro-denoise-metrics venv (manifest mode)",
    )
    parser.add_argument(
        "--bands", default=None, help="Comma-separated band filter for manifest mode (e.g. 'z,r')"
    )
    parser.add_argument(
        "--tracts",
        default=None,
        help="Comma-separated tract filter for manifest mode (e.g. '3829'); "
        "use it to evaluate only on tracts held out from a method's training",
    )
    parser.add_argument(
        "--mag-limit",
        type=parse_mag_limit,
        default=26.0,
        help="Truth AB magnitude cut (manifest mode): one value for all "
        "bands (e.g. '26') or per-band 'u:24.5,g:25.8,z:26'",
    )
    parser.add_argument(
        "--thresh", type=float, default=1.5, help="Detection threshold forwarded to metrics"
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Run each region/patch N times and report median/min/max cost "
        "spread (first repetition is the cold run; default 1)",
    )
    parser.add_argument(
        "--previews", action="store_true", help="Render before/after/residual PNGs per region"
    )
    parser.add_argument(
        "--list", action="store_true", help="List discovered astro-denoise method modules"
    )
    parser.add_argument("--tui", action="store_true", help="Launch the interactive dashboard")
    parser.add_argument(
        "--explain-metrics",
        action="store_true",
        help="Describe every metric (delegates to the metrics module; honors --metrics-python)",
    )


def _add_scaffold_arguments(parser):
    parser.add_argument(
        "--new-method",
        metavar="NAME",
        help="Scaffold a ready-to-run astro-denoise-<NAME> method module (zero friction)",
    )
    parser.add_argument(
        "--methods-dir",
        type=Path,
        default=None,
        help="Where to create the scaffolded method (default: current directory)",
    )


def _add_distribution_arguments(parser):
    hf_group = parser.add_argument_group("Hugging Face distribution")
    hf_group.add_argument(
        "--fetch-dataset",
        metavar="REPO_ID",
        help="Download the curated block from a HF dataset repo into --curated-out",
    )
    hf_group.add_argument(
        "--push-dataset",
        metavar="REPO_ID",
        help="Upload the curated block in --curated-out to a HF dataset repo (owner only)",
    )


def _add_curation_arguments(parser):
    curate_group = parser.add_argument_group("dataset curation (--curate)")
    curate_group.add_argument(
        "--curate", action="store_true", help="Build the curated DC2 region block"
    )
    curate_group.add_argument("--coadd-root", type=Path, help="DC2 coadd root (has deepCoadd/)")
    curate_group.add_argument("--truth-root", type=Path, help="Directory with truth_tract*.parquet")
    curate_group.add_argument("--curated-out", type=Path, help="Output directory for the block")
    curate_group.add_argument("--size", type=int, default=256, help="Cutout size in pixels")
    curate_group.add_argument(
        "--regions-per-image", type=int, default=3, help="Cutouts sampled per coadd image"
    )
    curate_group.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Sampling seed; omit for a fresh one (recorded in the manifest)",
    )


def _add_figures_arguments(parser):
    figures_group = parser.add_argument_group("paper figures (--figures)")
    figures_group.add_argument(
        "--figures", action="store_true", help="Render paper figures from completed reports"
    )
    figures_group.add_argument(
        "--reports",
        default=None,
        help="Comma-separated report JSON paths (default: the three t3829 reports "
        "report_raw.json, report_bm3d_t3829.json, report_unet.json under --curated-out)",
    )
    figures_group.add_argument(
        "--figures-out",
        type=Path,
        default=None,
        help="Output directory for figures (default: <curated-out>/figures)",
    )
    figures_group.add_argument(
        "--refresh-sweep",
        action="store_true",
        help="Force re-running the threshold-sweep and D8 radius-sensitivity metrics "
        "instead of reusing the cached JSON",
    )
    figures_group.add_argument(
        "--skip-sweep",
        action="store_true",
        help="Skip the threshold-sweep figures (only the pure completeness_vs_mag and "
        "tradeoff figures, no metrics re-run)",
    )
    figures_group.add_argument(
        "--skip-d8", action="store_true", help="Skip the D8 matching-radius-sensitivity figure"
    )


def build_parser():
    parser = argparse.ArgumentParser(
        prog="python -m astro_denoise.bench",
        description="Orchestrate denoising benchmarks over FITS patch datasets.",
    )
    _add_run_arguments(parser)
    _add_scaffold_arguments(parser)
    _add_distribution_arguments(parser)
    _add_curation_arguments(parser)
    _add_figures_arguments(parser)
    return parser


def run_curate_mode(console, args, parser):
    if not args.coadd_root or not args.truth_root or not args.curated_out:
        parser.error("--curate needs --coadd-root, --truth-root and --curated-out")
    bands = args.bands.split(",") if args.bands else None
    manifest = curate(
        args.coadd_root,
        args.truth_root,
        args.curated_out,
        bands=bands,
        size=args.size,
        regions_per_image=args.regions_per_image,
        seed=args.seed,
    )
    console.print(
        f"[green]curated[/green] {manifest['n_regions']} regions "
        f"({', '.join(manifest['bands'])}) seed={manifest['seed']} "
        f"-> {args.curated_out}/manifest.json"
    )
    emit(
        {
            "status": "ok",
            "manifest": str(Path(args.curated_out) / "manifest.json"),
            "n_regions": manifest["n_regions"],
            "bands": manifest["bands"],
            "seed": manifest["seed"],
        }
    )
    return 0


def run_figures_mode(console, args, parser):
    from .figures import FigureOptions, default_report_paths, generate_all_figures

    curated_dir = args.curated_out or Path("data/curated")
    if args.reports:
        report_paths = [Path(p.strip()) for p in args.reports.split(",")]
    else:
        report_paths = default_report_paths(curated_dir)
    missing = [p for p in report_paths if not p.is_file()]
    if missing:
        parser.error("--figures: report(s) not found: " + ", ".join(str(p) for p in missing))
    figures_out = args.figures_out or curated_dir / "figures"

    def progress(index, total, name):
        console.print(f"[{index}/{total}] {name}")

    result = generate_all_figures(
        report_paths,
        figures_out,
        options=FigureOptions(
            metrics_python=args.metrics_python,
            refresh_sweep=args.refresh_sweep,
            skip_sweep=args.skip_sweep,
            skip_d8=args.skip_d8,
            progress=progress,
        ),
    )
    console.print(f"[green]figures[/green] -> {figures_out}")
    for name, path in result["produced"].items():
        console.print(f"  {name}: {path}")
    console.print(f"[cyan]{result['d8_summary']}[/cyan]")
    emit({"status": "ok", "figures_out": str(figures_out), **result})
    return 0


def _report_error(console, exc):
    console.print(f"[red]error:[/red] {exc}")
    emit({"status": "error", "error": str(exc)})
    return 1


def _handle_tui(console, args, parser):
    from .tui import run_tui

    return run_tui(manifest_path=args.manifest)


def _handle_new_method(console, args, parser):
    from .scaffold import scaffold_method

    try:
        repo_dir = scaffold_method(args.new_method, out_dir=args.methods_dir)
    except (ValueError, FileExistsError) as exc:
        return _report_error(console, exc)
    console.print(
        f"[green]scaffolded[/green] {repo_dir}\n"
        f"next steps:\n"
        f"  cd {repo_dir}\n"
        f"  uv sync --all-extras && uv run pytest   # ya pasa\n"
        f"  # implementa denoise() en src/astro_denoise_{args.new_method}/denoiser.py"
    )
    emit({"status": "ok", "scaffold": str(repo_dir), "algorithm": args.new_method})
    return 0


def _handle_explain_metrics(console, args, parser):
    import subprocess

    cmd = [args.metrics_python or sys.executable, "-m", "astro_denoise.metrics", "--explain"]
    return subprocess.run(cmd).returncode


def _handle_dataset_transfer(console, args, parser):
    from .hf import fetch_curated, push_curated

    out = args.curated_out or Path("data/curated")
    try:
        if args.fetch_dataset:
            manifest_path = fetch_curated(args.fetch_dataset, out)
            manifest = load_manifest(manifest_path)
            console.print(
                f"[green]fetched[/green] {manifest['n_regions']} regions "
                f"({', '.join(manifest['bands'])}) -> {manifest_path}"
            )
            emit(
                {
                    "status": "ok",
                    "manifest": str(manifest_path),
                    "n_regions": manifest["n_regions"],
                    "bands": manifest["bands"],
                }
            )
        else:
            url = push_curated(args.push_dataset, out)
            console.print(f"[green]pushed[/green] {out} -> {url}")
            emit({"status": "ok", "dataset": url})
        return 0
    except Exception as exc:
        return _report_error(console, exc)


def _handle_list(console, args, parser):
    methods = discover_methods()
    if methods:
        for name, ep in sorted(methods.items()):
            console.print(f"[bold]{name}[/bold] -> {ep.value}")
    else:
        console.print("no astro_denoise.methods entry points installed")
    emit({"status": "ok", "methods": sorted(methods)})
    return 0


def _handle_curate(console, args, parser):
    try:
        return run_curate_mode(console, args, parser)
    except Exception as exc:
        return _report_error(console, exc)


def _handle_figures(console, args, parser):
    try:
        return run_figures_mode(console, args, parser)
    except Exception as exc:
        return _report_error(console, exc)


def _handle_run(console, args, parser):
    if not args.algo or not (args.data_dir or args.manifest):
        parser.error(
            "--algo with --data-dir or --manifest is required (or --list/--curate/--figures/--tui)"
        )
    if args.repeats < 1:
        parser.error("--repeats must be >= 1")

    def progress(index, total, name):
        console.print(f"[{index}/{total}] {name}")

    try:
        if args.manifest:
            manifest = load_manifest(args.manifest)
            config = args.config or discover_method_config(args.manifest, args.algo)
            if config is not None and args.config is None:
                console.print(f"[cyan]config[/cyan] {config} (shipped with the curated block)")
            report = run_curated_benchmark(
                manifest,
                args.algo,
                args.out_dir or args.manifest.parent,
                options=CuratedOptions(
                    method_python=args.python,
                    metrics_python=args.metrics_python,
                    config=config,
                    bands=args.bands.split(",") if args.bands else None,
                    tracts=[int(t) for t in args.tracts.split(",")] if args.tracts else None,
                    mag_limit=args.mag_limit,
                    thresh=args.thresh,
                    previews=args.previews,
                    repeats=args.repeats,
                    progress=progress,
                ),
            )
        else:
            report = run_benchmark(
                args.algo,
                args.data_dir,
                output_dir=args.out_dir,
                config=args.config,
                python=args.python,
                progress=progress,
                repeats=args.repeats,
            )
    except Exception as exc:
        return _report_error(console, exc)

    report["version"] = __version__
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print_report(console, report)
    emit({"status": "ok", "report": str(args.output), "summary": report["summary"]})
    return 0


def main(argv=None):
    console = Console(stderr=True)
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.tui:
        return _handle_tui(console, args, parser)
    if args.new_method:
        return _handle_new_method(console, args, parser)
    if args.explain_metrics:
        return _handle_explain_metrics(console, args, parser)
    if args.fetch_dataset or args.push_dataset:
        return _handle_dataset_transfer(console, args, parser)
    if args.list:
        return _handle_list(console, args, parser)
    if args.curate:
        return _handle_curate(console, args, parser)
    if args.figures:
        return _handle_figures(console, args, parser)
    return _handle_run(console, args, parser)


if __name__ == "__main__":
    sys.exit(main())
