# AutoSense measures visible sidewalks in street imagery

How often does a street-level view show a paved sidewalk? This pilot draws a sample from OpenStreetMap, compares human and model judgments, and weights observations by road class and time. A blocked paved sidewalk counts as present. This question says nothing about whether the sidewalk is usable.

**Keep human review.** The 75-image experiment below does not support automatic measurement. The old random gender coder and constant road scores have been retired. No data from those experiments enter this pipeline.

## What the human labels show

The Delhi Bikecam sample has 465 explicit positives in 1,457 readable views within the target, or **31.9%**. Weighting the 15 road-by-hour cells by OSM segment counts and equal daytime blocks gives **18.9%**. Residential roads make up 474,897 of 580,608 mapped segments but only 503 of the 1,457 readable observations. For example, 25 of 192 residential morning frames show pavement, compared with 31 of 51 primary-road frames.

The Delhi figure is a **route-based scenario**. It would describe the frame only if the filmed routes, directions and readable labels represented other observations within each cell. The footage cannot establish that. The conditional standard error of 1.82 percentage points allows for dependence within 373 videos. It excludes route selection and annotation error. Setting every unknown response in the selected frames to zero or one gives 15.3% to 32.6%.

| Source and city | Readable in target | Observed | Target mass with labels | Rate on supported cells |
|---|---:|---:|---:|---:|
| Bikecam Delhi | 1,457 | 31.9% | 100% | 18.9% |
| Bikecam Mumbai | 1,735 | 76.0% | 99.5% | 64.9% |
| Bikecam Navi Mumbai | 1,309 | 67.1% | 98.8% | 61.6% |
| StreetSight Delhi | 630 | 21.6% | 50.0% | 24.8% |
| StreetSight Mumbai | 550 | 56.9% | 90.0% | 51.4% |
| StreetSight Navi Mumbai | 388 | 40.7% | 97.3% | 35.1% |

The last column renormalizes over cells with an explicit answer. It cannot rank cities with different coverage. Only Delhi Bikecam has an estimate for every cell. Bangalore has no matching OSM frame in this snapshot. Its labels enter the transfer experiment. [Coverage](results/coverage.csv) · [Cell counts and weights](results/cells.csv) · [Estimates and missingness](results/estimates.csv)

## Reproduce the analysis

Run from this directory alongside [geo-sampling](https://github.com/geosensing/geo-sampling), [StreetSight](https://github.com/geosensing/streetsight) and [Bikecam](https://github.com/geosensing/mw_bikecam_india). Tested with Python 3.13 and sibling revisions cc678fc, c7790a7 and 58c4fc9 respectively. The sibling workspaces include local data. A fresh checkout alone may lack the materialized tables and image batch. Check [file hashes](results/inputs.sha256) and local [Git objects](results/exports.csv) first. No paid collection, remote inference or raw image redistribution is required.

```sh
shasum -a 256 -c results/inputs.sha256
uv sync --locked --python 3.13
uv run --no-sync make check
uv run --no-sync make analysis
```

The analysis uses the sibling OSM midpoint files and checks the 4,500 sampled locations against the frame, coverage records and 1,942 human-reviewed views. It checks the Bikecam task and annotation IDs against the Label Studio objects in local Git for all 9,240 frames. The June Delhi snapshot takes precedence over May, which supplies 16 missing records. StreetSight uses the v2 object in labels.py. Blank and “Not visible” remain unknown. Read [the design](DESIGN.md) before interpreting these estimates.

## Collect a new city sample

```sh
uv run python sampling.py Mumbai --seed 42 --n 20 --out work/draw.csv
uv run python field.py work/draw.csv work/responses.csv
```

The first command produces 300 assignments. It draws 20 distinct segment midpoints per class per block with geo-sampling and randomizes the viewing direction. Selection is independent across blocks. Each row records the OSM identifier, coordinates, inclusion probability and intended heading. For example, Mumbai's primary-road probability is 20/7,993. Freeze the draw and define calendar days and camera protocol before fieldwork. Capture at the assigned point and heading, with a fixed field of view, in the specified local block. Record deviations and failed visits independently. Never substitute a convenient street.

Supply one row per completed assignment in responses.csv. Copy the assignment id. Record the observed local hour (0–23), actual cardinal heading, an optional relative image path, and a human y of 1, 0 or blank. An example of the format follows. It is not an observation.

```csv
id,hour,heading,image,y
Mumbai_19548_08-11,9,0,photos/example.jpg,1
```

Missing assignments stay in the denominator for the missingness scenarios. The code checks the frame, heading and time block. Actual capture location and calendar compliance still require field verification. Use a fresh output directory for each run. With an authorized local image folder and the server below, add `--vlm` to score the same draw separately. Never replace missing human observations with model guesses.

## Can we automate this?

The Bikecam validation batch contains 100 embedded photos. One test-drive frame failed the current key match, and 24 images have a blank answer. The historical validation CSV says false for every sidewalk. We instead matched the original task, video and image to the current explicit labels, then split the remaining 75 photos by video (42 videos, five folds).

| Method | Scored | Correct positives | Correct negatives |
|---|---:|---:|---:|
| Training prevalence | 75 | 55/55 | 0/20 |
| Local image classifier | 75 | 51/55 | 4/20 |
| SmolVLM 500M | 75 | 55/55 | 0/20 |
| Qwen2.5 VL 3B | 36 | 13/28 | 7/8 |

The local classifier fits logistic regression to oriented edges and a coarse color grid. Its mean squared probability error improves from 0.212 to 0.189 but it gets exactly as many decisions right as always saying yes. Qwen produced 39 unclear or unusable replies. Its accuracy on answered cases is selective. No automatic labels enter the human estimates.

A separate road-and-hour model held out one city at a time on all 7,001 explicit Bikecam answers. Its estimated prevalence missed the held-out city by 21–32 percentage points. Metadata alone cannot fill the missing pictures. [Image validation](results/vision.csv) · [City transfer](results/city_holdout.csv)

### Local vision runs

Use [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md) (tested build 9740). Start one server at a time on loopback with the model and matching projector from [SmolVLM](https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/tree/72e986006ef53e37cdd3f6d4241c90b0f01df376) or [Qwen](https://huggingface.co/ggml-org/Qwen2.5-VL-3B-Instruct-GGUF/tree/5037fcf163dd95d1e41d1974465f0898ed108ca2). Both use the Q8_0 projector. The model filename without .gguf must match the requested name. For example, from the directory holding the models run

```sh
llama-server -m Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf --mmproj mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf --host 127.0.0.1 --port 18742 -c 2048 -np 1 --no-webui
```

Run the matching command from AutoSense for each server, then compare. Image-level outputs stay under ignored work/. A cache key binds the image bytes, model name and prompt. Use a new cache if changing preprocessing or weights.

```sh
uv run python vision.py --vlm --model SmolVLM-500M-Instruct-Q8_0 --cache work/smol
uv run python vision.py --vlm --cache work/qwen
uv run python compare.py
```

For a full city-held-out image check, mount the Bikecam archive and run

```sh
uv run python vision.py --frames ../mw_bikecam_india/data/annotation_task --cache work/full
```

This writes a linkage audit and requires matched images in every city. Inspect unmatched filenames and coverage before interpreting the held-out metrics. Only uniquely resolved filenames are used. Repeated image hashes stop fitting. The drive was unavailable during the pilot. We used only collector-owned Bikecam photos for image modeling. [Google Maps Platform terms](https://cloud.google.com/maps-platform/terms) restrict model development and evaluation using Maps content. Check applicable permissions before adding any other imagery.

Map frame © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). These are frozen segment counts. Changing segmentation changes the target. Estimating a kilometer-weighted quantity requires road lengths or geometries.

## Global Street View road attributes (82 cities)

[global_streetview/README.md](global_streetview/README.md) extends this work to the 9,997 Google Street View images sampled across 82 cities in [mw_streetview](https://github.com/geosensing/mw_streetview). It validates `gemini-3.8-flash` against a 302-image manual audit from [streetsense](https://github.com/geosensing/streetsense) (kappa 0.72 on clear road markings, 0.65 on paved sidewalks, 0.60 on noticeable litter, 0.40 on surface cracks, 0.18 on potholes) and joins the coded attributes 1-to-1 on `location_id`. The source JPEGs, per-image SHA-256 manifest, raw API responses, and coded table are archived in a restricted Zenodo dataset at [doi:10.5281/zenodo.25768739](https://doi.org/10.5281/zenodo.25768739).
