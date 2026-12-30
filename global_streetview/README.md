# Road conditions in Google Street View across 82 cities

Across 9,516 usable Google Street View road frames in 82 cities, paved sidewalks appear in 70.2% of views in Europe and Central Asia and 69.2% in the Americas, compared with 10.1% in Sub-Saharan Africa and 6.9% in South Asia. Noticeable litter runs the other way, from 3.5% of usable views in Europe and Central Asia to 35.4% in South Asia. Clear road markings appear in 39.8% of views in Europe and Central Asia and 31.0% in East Asia and Pacific, against 8.9% in Sub-Saharan Africa and 14.4% in South Asia.

These figures come from coding all 9,997 images collected for [mw_streetview](https://github.com/geosensing/mw_streetview) with `gemini-3.8-flash` via the Gemini Batch API (9,997 succeeded, 0 errors, total spend $9.17). The model classified 481 frames as non-road views, such as indoor panoramas, obstructed lenses, or blank imagery, leaving 9,516 usable road views. Every row in [mw_streetview_road_attributes.csv.gz](outputs/mw_streetview_road_attributes.csv.gz) joins 1-to-1 on `location_id` to `mw_streetview`'s location, city, and pedestrian tables.

## Regional shares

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

Sidewalks and clear markings track each other across regions, except in East Asia and Pacific where 31.0% of usable frames show clear markings but only 22.7% show a paved sidewalk. Surface cracks peak in the Americas (41.6%) and Middle East, North Africa, Afghanistan and Pakistan (34.8%), where asphalt roads are common and unpaved surfaces are rarer than in Sub-Saharan Africa (11.1%).

## Validation against manual coding

Before running the 82-city batch, we benchmarked `gemini-3.8-flash` on the 302-image manual audit from [streetsense](https://github.com/geosensing/streetsense) (`data/raw/ko/`, covering Bangkok, Jakarta, and Lagos). We used the [v2 prompt](prompts/road_attributes_v2.txt), which asks for noticeable litter rather than any single piece of trash and codes road markings explicitly into three categories (`clear`, `not_clear`, `none`).

| Attribute | Agreement | Cohen's kappa | Manual rate | Model rate |
|---|---:|---:|---:|---:|
| Clear road markings | 86.8% | 0.72 | 31.8% | 42.4% |
| Paved sidewalk | 82.8% | 0.65 | 45.7% | 48.3% |
| Noticeable litter | 87.4% | 0.60 | 15.6% | 23.5% |
| Surface cracks | 81.5% | 0.40 | 16.9% | 21.5% |
| Potholes | 92.4% | 0.18 | 7.6% | 2.0% |

The model matches manual coding closely on clear road markings (kappa 0.72), paved sidewalks (0.65), and noticeable litter (0.60), with a mild positive bias on markings and litter. Agreement drops to 0.40 on surface cracks and 0.18 on potholes. At 640 by 640 pixels from a single camera angle, shadows, asphalt patches, wet spots, and stitching blur fool both human coders and vision models on potholes, so pothole flags are retained only for completeness.

## Archived images and data

The 9,997 source JPEGs, per-image SHA-256 manifest, coded attributes, raw Gemini Batch API responses, and prompt text are archived in a restricted Zenodo dataset: [doi:10.5281/zenodo.25768739](https://doi.org/10.5281/zenodo.25768739). Access is restricted to academic researchers for verification and replication because the photographs are Google Street View frames subject to Google Maps Platform Terms of Service and privacy considerations.

After downloading the archive, verify file integrity with:

```sh
shasum -a 256 -c SHA256SUMS
```

This folder stores the compact derived files directly so downstream analysis runs offline:

- [data/mw_manifest.csv.gz](data/mw_manifest.csv.gz): 9,997-row sampling and city manifest joined on `location_id`.
- [outputs/mw_streetview_road_attributes.csv.gz](outputs/mw_streetview_road_attributes.csv.gz): 9,997-row table with road attributes joined 1-to-1 on `location_id`.
- [outputs/mw_gemini_3_8_flash_v2.jsonl.gz](outputs/mw_gemini_3_8_flash_v2.jsonl.gz): raw Gemini Batch API JSONL responses for all 9,997 images.
- [outputs/kim_gemini-3.8-flash_v2.jsonl](outputs/kim_gemini-3.8-flash_v2.jsonl): validation responses on the 302-image manual audit.
- [prompts/road_attributes_v2.txt](prompts/road_attributes_v2.txt): exact prompt used for validation and the 82-city batch.

## Reproduce the coding pass

Rebuild the manifest from local sibling checkouts of `mw_streetview` and `streetsight`, re-score the 302-image audit, or run the resumable Gemini Batch pipeline (requires `GEMINI_API_KEY`):

```sh
python3 global_streetview/prepare_mw_manifest.py
python3 global_streetview/benchmark_kim.py --model gemini-3.8-flash --stage full --cap-usd 0 --tag v2 --prompt global_streetview/prompts/road_attributes_v2.txt
python3 global_streetview/run_mw_batch.py submit --chunk-size 1000
python3 global_streetview/run_mw_batch.py status
python3 global_streetview/run_mw_batch.py collect
```
