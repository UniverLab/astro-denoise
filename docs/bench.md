# astro-denoise-bench

> Orquestador del ecosistema `astro-denoise`: benchmarking reproducible de
> algoritmos de denoising sobre imágenes astronómicas DESC DC2 / LSST.

Esta es la **implementación de referencia en Python**. No implementa
algoritmos ni métricas científicas — orquesta, mide y reporta. (La spec
original contempla una reimplementación futura en Rust para mediciones
computacionales desde fuera del proceso Python; el protocolo CLI es el mismo.)

## Responsabilidades

- **Descubrimiento de módulos** — detecta algoritmos instalados vía el grupo
  de entry points `astro_denoise.methods` (paquetes `astro-denoise-*`) y repos
  hermanos en disco (TUI).
- **Curación de dataset** — construye el bloque curado heterogéneo DC2:
  cutouts WCS-correctos + plano de varianza, muestreados de cada
  tract × patch × banda, descritos por un `manifest.json` reproducible.
- **Ejecución** — lanza cada algoritmo como proceso aislado con el protocolo
  CLI estándar (cada módulo conserva su propio venv) y mide tiempo de pared
  y memoria pico RSS (GNU time).
- **Evaluación** — en modo curado invoca `python -m astro_denoise.metrics`
  (mismo intérprete del bench, extra `metrics`) contra el truth catalog
  Parquet real, por región y banda; en modo clásico usa PSNR/SSIM/σ_sky
  con fallback numpy. El umbral de
  detección se ancla al RMS de fondo de la **región de entrada** (se pasa
  `--thresh-image` a metrics), de modo que todos los métodos se evalúan a la
  misma profundidad absoluta: un método que aplasta el fondo ya no "detecta
  más profundo" gratis. El reporte lo registra como `thresh_reference:
  "input"`.
- **Reporte** — consolida métricas por región en un reporte JSON con resumen
  global y **por banda**; opcionalmente renderiza previews PNG
  antes/después/residual por región.
- **TUI** — dashboard interactivo (`--tui`) para ver métodos acoplados,
  el dataset curado y la comparación algoritmo × banda.

## Instalación

```bash
uv sync --all-extras
```

Esto crea `.venv/` e instala el paquete en modo editable (`src/astro_denoise/bench/`),
registrando el comando `astro-denoise-bench` y las dependencias de desarrollo
(pytest, ruff, mypy).

## CLI

```bash
# Listar módulos de métodos descubiertos (entry points instalados)
python -m astro_denoise.bench --list

# 1) Curar el bloque heterogéneo DC2 (regiones × bandas + manifest)
python -m astro_denoise.bench --curate \
    --coadd-root data/coadd-t3828-t3829-small \
    --truth-root data/truth_match \
    --curated-out data/curated \
    [--size 256] [--regions-per-image 3] [--bands z,r] [--seed 12345]

# 2) Benchmark sobre el bloque curado con el motor de métricas real
python -m astro_denoise.bench \
    --algo bm3d \
    --manifest data/curated/manifest.json \
    --python ../astro-denoise-bm3d/.venv/bin/python \
    [--bands z,r] [--tracts 3829] [--mag-limit 26] [--previews] \
    [--repeats 3] \
    --output data/curated/report_bm3d.json

# `--tracts` restringe la evaluación a esos tracts: para métodos entrenados
# (p. ej. unet) evalúe SOLO en tracts excluidos de su entrenamiento, así el
# benchmark no puntúa regiones que la red ya vio.

# 3) Dashboard interactivo (métodos / dataset / comparación por banda)
python -m astro_denoise.bench --tui --manifest data/curated/manifest.json

# 4) Figuras del paper a partir de reportes ya completados
python -m astro_denoise.bench --figures --curated-out data/curated \
    [--reports report_raw.json,report_bm3d_t3829.json,report_unet.json] \
    [--figures-out data/curated/figures] [--refresh-sweep] \
    [--skip-sweep] [--skip-d8]

# Explicación de cada métrica (delega en python -m astro_denoise.metrics --explain)
python -m astro_denoise.bench --explain-metrics

# Crear un nuevo método con cero fricción (para otros investigadores)
python -m astro_denoise.bench --new-method wavelet [--methods-dir /ruta]
```

## Añadir un método nuevo (cero fricción)

`--new-method <nombre>` genera un repo `astro-denoise-<nombre>/` completo y
funcional: contrato `DenoiseMethod`, CLI con el protocolo JSON del bench,
entry point `astro_denoise.methods`, tests que **ya pasan**, y las mismas
convenciones del boilerplate ghscaff (layout `src/`, uv, CI centralizada,
Apache-2.0). El flujo del investigador:

```bash
python -m astro_denoise.bench --new-method wavelet
cd astro-denoise-wavelet
uv sync --all-extras && uv run pytest        # verde desde el minuto cero
# implementar denoise() en src/astro_denoise_wavelet/denoiser.py
cd ..
python -m astro_denoise.bench --algo wavelet \
    --manifest data/curated/manifest.json \
    --python astro-denoise-wavelet/.venv/bin/python
```

El esqueleto sin modificar es un pass-through: corre el benchmark tal cual y
sirve como baseline "sin denoising" en las comparaciones. El mismo template
puede publicarse como plantilla de ghscaff-boilerplate para el flujo
`ghscaff new` con repo GitHub.

### Modo clásico (pares sintéticos)

```bash
python -m astro_denoise.bench \
    --algo bm3d \
    --data-dir /path/to/data \
    --output report.json \
    [--config config.json] \
    [--python ../astro-denoise-bm3d/.venv/bin/python] \
    [--repeats 3]
```

- `--python` apunta al intérprete del venv propio del módulo; por defecto usa
  el intérprete actual. Las métricas corren en el mismo intérprete del bench
  (`astro_denoise.metrics`, extra `metrics`). Así cada módulo mantiene sus
  dependencias aisladas.
- `--config` se reenvía tal cual al módulo del método.
- En modo curado, si no se pasa `--config` y existe `<algo>_config.json`
  junto al manifest (p. ej. `bm3d_config.json` con
  `{"variance_hdu": "VARIANCE"}`), el runner lo usa automáticamente: así el
  método corre con la calibración del bloque (bm3d estima σ desde el plano
  de varianza en vez de MAD). El reporte registra en `config` la ruta usada
  (`null` si no hubo config).
- `--previews` escribe un PNG antes/después/residual por región
  (zscale + asinh compartido entre paneles).
- `--mag-limit` acepta un corte único (`26`) o por banda
  (`u:24.5,g:25.8,z:26`). Un corte único diluye la completitud en bandas
  poco profundas (u, g): fuentes truth demasiado débiles para ser
  detectables en esa banda entran al denominador. Con el formato por banda
  cada banda se corta a su propia profundidad; el mapeo debe cubrir todas
  las bandas del run y queda registrado en `mag_limit` del reporte.
- El muestreo de regiones es **pseudoaleatorio**: cada curación cubre zonas
  de cielo distintas; la semilla usada queda registrada en el manifest, así
  que un bloque publicado es exactamente regenerable con `--seed <valor>`.
- El reporte del modo curado agrupa las métricas globalmente y por banda
  (`summary.per_band`), e incluye memoria pico RSS por subproceso cuando
  GNU time está disponible.
- Cada `mean_<métrica>` del summary curado va acompañada de `std_<métrica>`
  (desviación estándar muestral entre regiones; `null` con menos de dos
  valores finitos) y `n_<métrica>`, para que las diferencias entre métodos
  puedan juzgarse contra la dispersión región-a-región.
- `--repeats N` (por defecto `1`, requiere `N >= 1`) ejecuta cada región o
  patch `N` veces para medir la estabilidad de los costes y distinguir el
  primer intento en frío (`cold: true`); véase `### Costes y repeticiones`.

## Distribución del bloque curado (Hugging Face)

El bloque curado es **autocontenido y portable**: el truth catalog se recorta
a la zona de cielo de las regiones (52 GB → cientos de KB) y se guarda dentro
del bloque con rutas relativas en el manifest. El dueño del dataset lo publica
una vez; cada usuario del benchmark lo descarga:

```bash
# Usuario del benchmark: descargar el bloque curado
python -m astro_denoise.bench --fetch-dataset <org>/astro-denoise-curated \
    --curated-out data/curated

# Dueño del dataset: publicar el bloque (requiere HF_TOKEN con permiso write)
python -m astro_denoise.bench --push-dataset <org>/astro-denoise-curated \
    --curated-out data/curated
```

- `--push-dataset` crea el repo dataset si no existe y excluye salidas de runs
  (`denoised_*`, `metrics_*`, `previews_*`, `report*.json`).
- Los pesos de los métodos entrenados se distribuirán por el mismo canal como
  repos de modelo.

## Layout del dataset

### Bloque curado DC2 (modo `--manifest`)

```
data/curated/
├── manifest.json          # contrato reproducible: regiones, bandas, truth (rutas relativas)
├── regions/               # cutouts FITS (imagen con WCS + HDU VARIANCE)
│   ├── t3828-p22-z-r0.fits
│   └── ...
├── truth/                 # truth catalogs recortados a la zona de las regiones
│   └── truth_tract3828.parquet
├── denoised_<algo>/       # salidas por método (no se distribuyen)
├── metrics_<algo>/        # JSON de métricas por región (no se distribuyen)
└── previews_<algo>/       # PNG antes/después/residual (no se distribuyen)
```

### Modo clásico (pares sintéticos, `--data-dir`)

```
data/
├── patch001_noisy.fits   # entrada del método
├── patch001_clean.fits   # referencia opcional (habilita PSNR/SSIM)
├── patch002_noisy.fits
└── ...
```

Archivos `*.fits` sin el sufijo `_noisy` también se aceptan como patches sin
referencia.

## Protocolo de comunicación

Cada módulo de algoritmo se invoca como proceso aislado:

```bash
python -m astro_denoise_<algo> --input patch.fits --output denoised.fits --config config.json
```

y debe devolver por stdout una línea JSON con metadatos mínimos (y
opcionalmente `elapsed_s` con su tiempo propio de cómputo en segundos; si lo
omite, `compute_time_s` queda en `null` y `compute_time_available: false`,
manteniendo `wall_time_s` y `peak_rss_mb`):

```json
{"algorithm": "bm3d", "version": "0.1.0", "status": "ok", "elapsed_s": 0.42}
```

## Reporte

`report.json` contiene una entrada por patch (tiempo de pared, status,
metadatos del método, métricas) y un bloque `summary`:

```json
{
  "algorithm": "bm3d",
  "n_patches": 50,
  "repeats": 1,
  "summary": {
    "n_ok": 50,
    "n_failed": 0,
    "mean_wall_time_s": 1.82,
    "throughput_patches_per_s": 0.55,
    "throughput_process_mpix_per_s": 0.14,
    "throughput_compute_mpix_per_s": 0.25,
    "compute_time_available": true,
    "warm_repetitions_available": false,
    "warm_repetitions_note": "no warm repetition",
    "mean_psnr": 33.9,
    "mean_ssim": 0.90,
    "mean_sky_sigma": 18.2
  },
  "environment": {"...": "..."},
  "runs": ["..."]
}
```

### Costes y repeticiones

Cada reporte registra `repeats` en la raíz y separa el tiempo de cómputo del
algoritmo (`compute_time_s`, tomado del `elapsed_s` que reporta el método) del
tiempo de pared del proceso medido por el harness (`wall_time_s`), junto con
`n_pixels` y el throughput en megapíxeles por segundo
(`throughput_process_mpix_per_s` y `throughput_compute_mpix_per_s`).

`wall_time_s` es el tiempo de pared medido por el harness con
`time.perf_counter()` alrededor del subproceso del método
(`bench.py:_execute_classic_once` / `bench.py:_execute_curated_once`), por lo
que incluye el arranque del proceso y la comunicación por IPC. `compute_time_s`
es el tiempo propio que el método reporta en su stdout como `elapsed_s`,
extraído por `cost.py:extract_compute_time`; queda en `null` (y
`compute_time_available: false`) cuando el campo falta, es inválido o es
negativo.

El pico de memoria residente (`peak_rss_mb`) lo mide `bench.py:_run_json_subprocess`
envolviendo el comando con `/usr/bin/time -f %M -o <archivo>`: toma el valor
reportado (RSS máximo en KB), lo convierte a MB dividiendo por 1024 y lo
redondea a 1 decimal, y lo adjunta al status como `peak_rss_mb`. Si GNU time
no está disponible no hay fallback: el campo queda ausente del status (y en
`null` en los registros curados y `repetitions`).

El throughput se calcula en `cost.py:compute_throughput_mpix` como
`(n_pixels / 1e6) / dt`, redondeado a 6 decimales; devuelve `null` cuando
`dt <= 0` o la entrada no es válida. `n_pixels` proviene de
`cost.py:image_pixel_count` (la primera HDU 2-D del FITS). En el modo clásico
el `summary` agrega el throughput como totales (`bench.py:aggregate_classic_throughput`,
vía `cost.py`): megapíxeles totales / segundos totales sobre los patches
exitosos, **no** el promedio de los throughputs por patch.

- **Modo curado**: cada región registra `wall_time_s`, `compute_time_s`,
  `peak_rss_mb`, `throughput_process_mpix_per_s`,
  `throughput_compute_mpix_per_s`, `compute_time_available` y `n_pixels`. El
  `summary` (global y `per_band`) incluye `mean_`, `std_` y `n_` para cada una
  de esas cinco claves más `compute_time_available`.
- **Modo clásico**: cada patch conserva sus campos previos (`wall_time_s`,
  `method_meta`, `metrics`, etc.) y añade `n_pixels`,
  `throughput_process_mpix_per_s`, `throughput_compute_mpix_per_s` y
  `compute_time_available`. El `summary` añade `throughput_process_mpix_per_s`,
  `throughput_compute_mpix_per_s` (agregados como suma de píxeles entre suma de
  tiempos sobre los patches exitosos) y `compute_time_available`.
- **Repeticiones (`--repeats N > 1`)**: los campos de coste de la
  región/patch pasan a reportar la mediana entre las repeticiones
  **templadas** (`cold: false`) y se añaden `repetitions` (lista con `repeat`
  `1..N`, `cold: true` únicamente en la primera repetición, y las métricas de
  coste de cada intento) y `cost_summary` (`median`, `min`, `max`, `n` por
  clave y `compute_time_available`), calculados también solo sobre las
  repeticiones templadas.
  - El resumen global (`summary`, y cada `per_band` en curado) calcula
    `median_<clave>`, `min_<clave>` y `max_<clave>` agrupando únicamente las
    repeticiones templadas de las corridas exitosas, de modo que el arranque
    en frío no arrastra el máximo ni la media. Las `mean_<clave>` del modo
    curado, y `mean_wall_time_s` junto con los throughputs agregados del modo
    clásico, usan las medianas templadas de cada región o patch.
  - `summary.cold` conserva los valores de las repeticiones frías (`median`,
    `min`, `max` y `n` por clave), así que el primer intento no se pierde.
  - `summary.warm_repetitions_available` indica si las estadísticas
    anteriores son templadas (`true`). Con `--repeats 1` no cambia nada más:
    vale `false`, `summary.warm_repetitions_note` es `"no warm repetition"` y
    no se añade `summary.cold`, porque no hay repetición templada.
  - Las claves agregadas son las cinco de coste en curado, y `wall_time_s`,
    `throughput_process_mpix_per_s` y `throughput_compute_mpix_per_s` en
    clásico. `repetitions` conserva el flag `cold` y los campos de cada
    intento.

**Límites**

- Los números son comparables solo en la misma máquina y bajo la misma carga
  (el bloque `environment` registra la carga de inicio en `load_avg_1min`).
- `peak_rss_mb` es el RSS del proceso hijo completo, que incluye el intérprete
  y sus imports, no solo el algoritmo.
- La memoria de GPU no forma parte de `peak_rss_mb`.

### Bloque `environment`

Ambos tipos de reporte (clásico y curado) incluyen un bloque `environment` que
describe la máquina y el software que produjeron los tiempos y la memoria, para
que dos corridas —o dos personas— puedan compararse con justicia o distinguirse:

- CPU (modelo, núcleos físicos y lógicos), RAM total en GB y modelo/memoria de
  la GPU (`"none"` cuando no hay una visible).
- SO y kernel, versión de Python del bench y del intérprete del método.
- Versiones de los paquetes que deciden los números: `numpy`, `scipy`,
  `astropy`, `scikit-image`, `sep`, `photutils`, y `torch`/`bm3d` del
  intérprete del método si están instalados (`"none"` si no).
- Carga media de un minuto al inicio de la corrida y el dispositivo que reporta
  cada método.

`environment.device` es el valor que reporta el método cuando lo informa (por
ejemplo `cuda:0` o `mps`). Si el método no lo informa, el bench deduce el
dispositivo en el que corrió: `"cpu"` cuando no hay GPU visible en la máquina
o cuando el intérprete del método ni siquiera tiene `torch` instalado (métodos
clásicos de CPU sobre una máquina con GPU). Solo queda `"unknown"` —con su
motivo en `environment.unknown.device`— cuando hay GPU y `torch` disponible (o
cuando no se pudo determinar si hay GPU), porque entonces no puede descartarse
su uso. Cuando el dispositivo se conoce, no aparece ninguna entrada `device` en
`environment.unknown`.

La recolección nunca falla una corrida: un campo que no se puede leer queda como
`"unknown"` y el motivo se registra en `environment.unknown`. Los campos previos
del reporte conservan nombre y significado.

## Figuras del paper (`--figures`)

`--figures` lee reportes de benchmark curado ya completados (por defecto
`report_raw.json`, `report_bm3d_t3829.json` y `report_unet.json` bajo
`--curated-out`) y renderiza en `--figures-out` (por defecto
`<curated-out>/figures/`):

- `completeness_vs_mag.png` — completitud vs. magnitud AB de verdad, un
  panel por banda; línea media por método sobre sus 3 regiones, sombreado
  min-max. Puro: solo lee el bloque `completeness_vs_mag` que cada
  `metrics_<algo>/<region>.json` ya trae — no relanza nada.
- `completeness_vs_threshold.png` / `purity_vs_threshold.png` — barrido de
  umbral de detección (`--thresh-sweep`, por defecto `1,1.5,2,3,5,8`),
  anclado al RMS de la región de entrada. Relanza el CLI de métricas por
  región (cacheado en `figures/sweep_<algo>.json`; `--refresh-sweep` fuerza
  recalcular).
- `completeness_purity_tradeoff.png` — pureza media vs. completitud media
  por banda con barras de error (std entre regiones), un marcador por
  método. Puro: solo lee `summary.per_band` de cada reporte.
- `matching_radius_sensitivity.png` (+ `.json`) — sensibilidad a
  `--radius` (1, 2, 3 px) en la banda representativa `r`, un punto por
  método; se relanza métricas 3 radios × 3 regiones × 3 métodos (cacheado,
  también respeta `--refresh-sweep`).
- `figures/README.md` — procedencia de cada PNG (reporte/campo de origen,
  umbrales del barrido, banda de D8).

`--skip-sweep` y `--skip-d8` permiten quedarse solo con las figuras puras
(sin relanzar métricas).

## Tests

```bash
uv run pytest
```

Además de las unidades (colección de patches, métricas fallback, summary),
la orquestación se prueba end-to-end contra un módulo de método falso
(`astro_denoise_fake`) materializado en un `PYTHONPATH` temporal, de modo
que el protocolo real de subprocesos se ejercita sin instalar denoisers.

## Desarrollo

```bash
uv run ruff format .
uv run ruff check .
uv run mypy src/
```

Las cuatro comprobaciones (format, lint, mypy, pytest) corren en CI vía el
workflow reusable [`UniverLab/workflows`](https://github.com/UniverLab/workflows).

## Estructura del proyecto

```
astro-denoise-bench/
├── pyproject.toml
├── src/
│   └── astro_denoise/bench/
│       ├── __init__.py
│       ├── __main__.py       # CLI entry point
│       ├── bench.py
│       ├── cost.py           # tiempos de cómputo/proceso, throughput y repeticiones
│       └── environment.py    # bloque `environment` de los reportes
├── tests/
└── README.md
```

---
Este módulo forma parte de la plataforma `astro-denoise`.
