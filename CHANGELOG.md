# Changelog

## [0.6.0] - 2026-12-09

### Added

- Every benchmark report records the machine and software environment: CPU, cores, RAM, GPU or none, operating system, Python, package versions, load average and the device the method ran on.
- Compute time (reported by the method) is reported apart from process time (the whole subprocess, including interpreter start and imports), with throughput in megapixels per second for each.
- `--repeats N` runs each region N times and reports median, min and max; the first repetition is flagged as the cold run and kept out of the warm summary.
- `docs/bench.md` explains how each cost number is measured and when it is comparable.

## [0.5.0] - 2026-12-09

### Changed

- SSIM now uses the window of Wang et al. (2004), an 11x11 Gaussian with sigma 1.5, instead of the 7x7 uniform window of scikit-image. SSIM values are not comparable with those of 0.4.0.

### Added

- Reference-value tests for every metric and, in `docs/metrics.md`, the published sources each one follows and where it departs.

### Security

- `filelock` updated past published advisories; science dependencies stay pinned.

## [0.4.0] - 2026-11-05

### Changed

- The three packages are now one distribution, `astro-denoise`, with the extras `bench` and `metrics`.
- The harness and the metrics are imported as `astro_denoise.bench` and `astro_denoise.metrics`; `python -m astro_denoise_bench` and `python -m astro_denoise_metrics` become `python -m astro_denoise.bench` and `python -m astro_denoise.metrics`. The console scripts and the method plugin protocol do not change.
- Internal functions take option objects (`MetricsOptions`, `CuratedOptions`, `FigureOptions`); the command line and the report do not change.

### Security

- Dependencies updated to clear known vulnerabilities (pillow, anyio, certifi, filelock); science dependencies stay pinned.

### Fixed

- The lab's Python CI now runs on this repository.
