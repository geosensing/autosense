# AutoSense measures visible street infrastructure in street-level imagery

Across 9,516 usable Google Street View road frames in 82 cities, paved sidewalks appear in 70.2% of views in Europe and Central Asia and 69.2% in the Americas, compared with 10.1% in Sub-Saharan Africa and 6.9% in South Asia. Noticeable litter runs the other way, from 3.5% in Europe and Central Asia to 35.4% in South Asia.

This repository holds two related pipelines in one layout: the 82-city global Street View coding pass (`gemini-3.8-flash`) and the earlier India three-city sidewalk pilot (Bikecam, StreetSight, and local vision models). Manuscript and design notes live in [ms/main.tex](ms/main.tex), data stages in [data/README.md](data/README.md), reusable modules in `src/autosense/`, runnable scripts in `scripts/`, and summary tables in `tabs/`.

## Global Street View road attributes (82 cities)

We coded all 9,997 Google Street View images collected for [mw_streetview](https://github.com/geosensing/mw_streetview) with `gemini-3.8-flash` via the Gemini Batch API (9,997 succeeded, 0 errors, total spend $9.17). The model classified 481 frames as non-road views, leaving 9,516 usable road views. Every row in [data/release/global_streetview_road_attributes.csv.gz](data/release/global_streetview_road_attributes.csv.gz) joins 1-to-1 on `location_id` to `mw_streetview`'s location, city, and pedestrian tables.

The table below reports unweighted shares among usable single-angle 640 by 640 frames where Google returned a panorama. Because Street View coverage varies across cities and road classes, these shares describe the photographed streets rather than road-length-weighted regional totals. Pothole rates stay low everywhere (0.3% to 3.0%) and should not be read as road quality rankings; validation below shows that 640 by 640 frames cannot support reliable pothole coding.

| Region | Usable road views | Paved sidewalk | Clear road markings | Noticeable litter | Surface cracks | Potholes |
|---|---:|---:|---:|---:|---:|---:|
| Europe & Central Asia | 2,303 | 70.2% | 39.8% | 3.5% | 25.3% | 0.3% |
| Americas | 2,198 | 69.2% | 26.3% | 10.4% | 41.6% | 0.4% |
| Middle East, North Africa, Afghanistan & Pakistan | 744 | 52.7% | 23.4% | 17.2% | 34.8% | 2.0% |
| East Asia & Pacific | 1,333 | 22.7% | 31.0% | 9.5% | 24.4% | 1.5% |
| Sub-Saharan Africa | 695 | 10.1% | 8.9% | 23.9% | 11.1% | 3.0% |
| South Asia | 2,243 | 6.9% | 14.4% | 35.4% | 16.3% | 2.3% |
| All usable road views | 9,516 | 42.6% | 25.9% | 16.0% | 26.5% | 1.3% |

Before running the 82-city batch, we benchmarked `gemini-3.8-flash` on the 302-image manual audit from [streetsense](https://github.com/geosensing/streetsense) (`data/raw/ko/`, covering Bangkok, Jakarta, and Lagos) using [prompts/road_attributes.txt](prompts/road_attributes.txt).

| Attribute | Agreement | Cohen's kappa | Manual rate | Model rate |
|---|---:|---:|---:|---:|
| Clear road markings | 86.8% | 0.72 | 31.8% | 42.4% |
| Paved sidewalk | 82.8% | 0.65 | 45.7% | 48.3% |
| Noticeable litter | 87.4% | 0.60 | 15.6% | 23.5% |
| Surface cracks | 81.5% | 0.40 | 16.9% | 21.5% |
| Potholes | 92.4% | 0.18 | 7.6% | 2.0% |

The model matches manual coding closely on clear road markings (kappa 0.72), paved sidewalks (0.65), and noticeable litter (0.60), drops to 0.40 on surface cracks, and fails on potholes (0.18). The 9,997 source JPEGs, per-image SHA-256 manifest, raw API responses, and coded table are archived under restricted access at [doi:10.5281/zenodo.25768739](https://doi.org/10.5281/zenodo.25768739). See [data/README.md](data/README.md) for file checksums and schema details.

## India sidewalk pilot (human labels and local vision models)

In the earlier India pilot, the Delhi Bikecam sample has 465 explicit positives in 1,457 readable views within the target, or **31.9%**. Weighting the 15 road-by-hour cells by OpenStreetMap segment counts and equal daytime blocks gives **18.9%** (conditional standard error 1.82 percentage points across 373 videos; setting every unknown response to zero or one gives 15.3% to 32.6%). A blocked paved sidewalk counts as present; this question says nothing about whether the sidewalk is usable.

| Source and city | Readable in target | Observed | Target mass with labels | Rate on supported cells |
|---|---:|---:|---:|---:|
| Bikecam Delhi | 1,457 | 31.9% | 100% | 18.9% |
| Bikecam Mumbai | 1,735 | 76.0% | 99.5% | 64.9% |
| Bikecam Navi Mumbai | 1,309 | 67.1% | 98.8% | 61.6% |
| StreetSight Delhi | 630 | 21.6% | 50.0% | 24.8% |
| StreetSight Mumbai | 550 | 56.9% | 90.0% | 51.4% |
| StreetSight Navi Mumbai | 388 | 40.7% | 97.3% | 35.1% |

The last column renormalizes over cells with an explicit answer and cannot rank cities with different coverage. [Coverage](tabs/coverage.csv) · [Cell counts and weights](tabs/cells.csv) · [Estimates and missingness](tabs/estimates.csv) · [Image validation](tabs/vision.csv) · [City transfer](tabs/city_holdout.csv).

On the 75-image Mumbai Bikecam validation set (42 videos, five folds), small local models did not beat constant prevalence: SmolVLM 500M predicted yes on all 75 frames, Qwen2.5-VL 3B produced 39 unusable replies, and a local edge-and-color classifier matched constant accuracy (51/55 positives, 4/20 negatives). No local-model predictions enter the human estimates.

## Reproduce the pipelines

Run from the repository root alongside [geo-sampling](https://github.com/geosensing/geo-sampling), [StreetSight](https://github.com/geosensing/streetsight), [Bikecam](https://github.com/geosensing/mw_bikecam_india), and [mw_streetview](https://github.com/geosensing/mw_streetview).

```sh
shasum -a 256 -c tabs/inputs.sha256
uv sync --locked --python 3.13
uv run --no-sync make check
uv run --no-sync make analysis
```

To rebuild the 82-city manifest, re-score the 302-image audit, or run the resumable Gemini Batch pass (requires `GEMINI_API_KEY`):

```sh
uv run --no-sync python scripts/03_prepare_global_manifest.py
uv run --no-sync python scripts/04_benchmark_streetsense_audit.py --model gemini-3.8-flash --stage full --cap-usd 0 --prompt prompts/road_attributes.txt
uv run --no-sync python scripts/05_run_global_batch.py submit --chunk-size 1000
uv run --no-sync python scripts/05_run_global_batch.py status
uv run --no-sync python scripts/05_run_global_batch.py collect
```

To draw a new city sample and score completed field responses:

```sh
PYTHONPATH=src uv run --no-sync python -m autosense.sampling Mumbai --seed 42 --n 20 --out work/draw.csv
PYTHONPATH=src uv run --no-sync python -m autosense.field work/draw.csv work/responses.csv
```

Map frame © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). [Google Maps Platform terms](https://cloud.google.com/maps-platform/terms) restrict model development and evaluation using Maps content.
