# AutoSense: automated road-condition measurement from street-level imagery

Frontier vision-language models (`gemini-3.8-flash`, under $0.001 per image in batch mode) can measure visible street infrastructure at global scale only when paired with two safeguards: a frozen OpenStreetMap sampling frame that tracks where Google Street View fails to return an image, and a human audit that separates measurable attributes from unmeasurable ones.

Across 9,516 usable Google Street View road frames in 82 cities and 6 world regions, visible pedestrian infrastructure and street cleanliness diverge sharply by region. Paved sidewalks appear in 70.2% of photographed streets in Europe and Central Asia and 69.2% in the Americas, compared with 10.1% in Sub-Saharan Africa and 6.9% in South Asia. Noticeable litter runs the other way, from 3.5% in Europe and Central Asia to 35.4% in South Asia, and clear road markings follow a similar split (39.8% in Europe and Central Asia versus 8.9% in Sub-Saharan Africa and 14.4% in South Asia). Because Street View coverage varies by city and road class, unweighted image shares describe photographed streets rather than road-length-weighted city totals.

## Validation against manual coding

Before running the 82-city batch, we benchmarked `gemini-3.8-flash` on the 302-image manual audit from [streetsense](https://github.com/geosensing/streetsense) (`data/raw/ko/`, covering Bangkok, Jakarta, and Lagos) using [prompts/road_attributes.txt](prompts/road_attributes.txt).

| Attribute | Agreement | Cohen's kappa | Manual rate | Model rate |
|---|---:|---:|---:|---:|
| Clear road markings | 86.8% | 0.72 | 31.8% | 42.4% |
| Paved sidewalk | 82.8% | 0.65 | 45.7% | 48.3% |
| Noticeable litter | 87.4% | 0.60 | 15.6% | 23.5% |
| Surface cracks | 81.5% | 0.40 | 16.9% | 21.5% |
| Potholes | 92.4% | 0.18 | 7.6% | 2.0% |

The model matches manual coding closely on clear road markings (kappa 0.72), paved sidewalks (0.65), and noticeable litter (0.60), agrees moderately on surface cracks (0.40), and fails on potholes (0.18). At 640 by 640 pixels from a single camera angle, shadows, asphalt patches, wet spots, and stitching blur fool both humans and vision models on potholes, so pothole flags are retained only for completeness.

## Regional shares across 82 cities

We coded all 9,997 Google Street View images collected for [mw_streetview](https://github.com/geosensing/mw_streetview) with `gemini-3.8-flash` via the Gemini Batch API (9,997 succeeded, 0 errors, total spend $9.17). The model classified 481 frames as non-road views, leaving 9,516 usable road views. Every row in [data/release/global_streetview_road_attributes.csv.gz](data/release/global_streetview_road_attributes.csv.gz) joins 1-to-1 on `location_id` to `mw_streetview`'s location, city, and pedestrian tables.

| Region | Usable road views | Paved sidewalk | Clear road markings | Noticeable litter | Surface cracks | Potholes |
|---|---:|---:|---:|---:|---:|---:|
| Europe & Central Asia | 2,303 | 70.2% | 39.8% | 3.5% | 25.3% | 0.3% |
| Americas | 2,198 | 69.2% | 26.3% | 10.4% | 41.6% | 0.4% |
| Middle East, North Africa, Afghanistan & Pakistan | 744 | 52.7% | 23.4% | 17.2% | 34.8% | 2.0% |
| East Asia & Pacific | 1,333 | 22.7% | 31.0% | 9.5% | 24.4% | 1.5% |
| Sub-Saharan Africa | 695 | 10.1% | 8.9% | 23.9% | 11.1% | 3.0% |
| South Asia | 2,243 | 6.9% | 14.4% | 35.4% | 16.3% | 2.3% |
| All usable road views | 9,516 | 42.6% | 25.9% | 16.0% | 26.5% | 1.3% |

Sidewalks and clear markings move together across regions, except in East Asia and Pacific where 31.0% of usable frames show clear markings but only 22.7% show a paved sidewalk. Surface cracks peak in the Americas (41.6%) and Middle East, North Africa, Afghanistan and Pakistan (34.8%), where asphalt roads are common and unpaved roads are rarer than in Sub-Saharan Africa (11.1%).

## Archived images and repository layout

The 9,997 source JPEGs, per-image SHA-256 manifest, coded attributes, raw Gemini Batch API responses, and prompt text are archived in a restricted Zenodo dataset: [doi:10.5281/zenodo.25768739](https://doi.org/10.5281/zenodo.25768739). See [data/README.md](data/README.md) for checksums and file schemas, and [ms/main.tex](ms/main.tex) for the working manuscript draft.

## Reproduce the pipeline

Run tests and linting offline from the repository root:

```sh
uv sync --locked --python 3.13
uv run --no-sync make check
```

To rebuild the intermediate manifest from a sibling checkout of `mw_streetview`, re-score the 302-image manual audit, or run the resumable Gemini Batch pass (requires `GEMINI_API_KEY`):

```sh
uv run --no-sync python scripts/01_prepare_manifest.py
uv run --no-sync python scripts/02_benchmark_audit.py --model gemini-3.8-flash --stage full --cap-usd 0
uv run --no-sync python scripts/03_run_batch.py submit --chunk-size 1000
uv run --no-sync python scripts/03_run_batch.py status
uv run --no-sync python scripts/03_run_batch.py collect
```

Map frame © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). [Google Maps Platform terms](https://cloud.google.com/maps-platform/terms) restrict model development and evaluation using Maps content.
