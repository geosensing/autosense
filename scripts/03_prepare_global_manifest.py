"""prepare_mw_manifest.py

Build the 9,997-image mw_streetview manifest keyed by location_id, joining
city, region, OSM road class, sampling weights, pedestrian counts, and local
JPEG paths (offline; zero API calls).

Outputs:
    data/build/global_streetview_manifest.csv.gz
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
GEOSENSING = REPO.parent
MW_DATA = GEOSENSING / "mw_streetview" / "data"
IMG_DIR = GEOSENSING / "streetsight" / "data" / "cities" / "google_images" / "images"
OUT_PATH = REPO / "data" / "build" / "global_streetview_manifest.csv.gz"


def main() -> None:
    # 1. Load mw_streetview tables ---
    images = pd.read_csv(MW_DATA / "images.csv.gz")
    locations = pd.read_csv(MW_DATA / "locations.csv.gz")
    cities = pd.read_csv(MW_DATA / "cities.csv")

    assert images["location_id"].is_unique, "Duplicate location_id in images.csv.gz"
    assert locations[
        "location_id"
    ].is_unique, "Duplicate location_id in locations.csv.gz"

    # 2. Join on location_id and sampling_unit ---
    loc_cols = [
        "location_id",
        "region",
        "osm_type",
        "route_family",
        "lat",
        "lon",
        "coverage_state",
        "panorama_key",
    ]
    city_cols = [
        "sampling_unit",
        "iso3",
        "population_2025",
        "p_regional",
        "p_any",
        "regional",
        "road_length_km",
    ]
    merged = images.merge(
        locations.loc[:, loc_cols],
        on="location_id",
        how="left",
        validate="1:1",
    ).merge(
        cities.loc[:, city_cols],
        on="sampling_unit",
        how="left",
        validate="m:1",
    )

    # 3. Verify local JPEG presence without storing machine-specific paths ---
    merged["image_filename"] = merged["location_id"].map(lambda lid: f"{lid}.jpg")
    merged["image_exists"] = merged["image_filename"].map(
        lambda name: (IMG_DIR / name).is_file()
    )
    n_missing = int((~merged["image_exists"]).sum())
    if n_missing:
        raise FileNotFoundError(f"{n_missing} JPEGs missing under {IMG_DIR}")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(OUT_PATH, index=False, compression="gzip")

    LOGGER.info(
        "Wrote %s: %d rows across %d cities, %d regions (0 missing JPEGs)",
        OUT_PATH,
        len(merged),
        merged["sampling_unit"].nunique(),
        merged["region"].nunique(),
    )
    LOGGER.info(
        "Route families:\n%s", merged["route_family"].value_counts().to_string()
    )
    LOGGER.info(
        "Top OSM road classes:\n%s",
        merged["osm_type"].value_counts().head(8).to_string(),
    )


if __name__ == "__main__":
    main()
