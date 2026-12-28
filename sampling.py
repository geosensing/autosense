"""Sample frozen OSM midpoint frames. Aggregate one value per site and time."""

import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
from geo_sampling import RoadSampler, RoadSegment

ROOT = Path("../streetsight")
CITIES = ("Delhi", "Mumbai", "Navi Mumbai")
ROADS = {"residential", "primary", "secondary", "tertiary", "unclassified"}
BLOCKS = ("08-11", "12-15", "16-19")
KEY = ["road", "slot"]


def frame(city, root=ROOT):
    path = root / "data/roads" / (city.lower().replace(" ", "_") + "_roads.csv")
    roads = pd.read_csv(
        path, usecols=["segment_id", "osm_id", "lat", "lon", "osm_type"]
    ).rename(columns={"osm_type": "road"})
    if (
        roads.isna().any().any()
        or roads.segment_id.duplicated().any()
        or set(roads.road) != ROADS
        or not roads.lat.between(-90, 90).all()
        or not roads.lon.between(-180, 180).all()
    ):
        raise ValueError("Invalid OSM midpoint frame")
    return roads


def targets(roads, slots):
    if not slots or len(slots) != len(set(slots)):
        raise ValueError("Expected distinct time blocks")
    counts = roads.groupby("road").size().reset_index(name="segments")
    grid = counts.merge(pd.DataFrame({"slot": slots}), how="cross")
    grid["weight"] = grid.segments / grid.segments.sum()
    return grid


def assignment_ids(plan):
    city = plan.city.str.replace(" ", "_", regex=False)
    return city + "_" + plan.site.astype(str) + "_" + plan.slot


def draw(roads, city, n, seed):
    if n < 1 or n > roads.groupby("road").size().min():
        raise ValueError("Insufficient segments for balanced allocation")
    rng = random.Random(seed)
    records = []
    for road, g in roads.groupby("road"):
        # Frozen midpoints have no endpoints. Never infer length from them.
        pool = [
            RoadSegment(
                r.segment_id, str(r.osm_id), "", road, r.lat, r.lon, r.lat, r.lon
            )
            for r in g.itertuples()
        ]
        sampler = RoadSampler(pool)
        for slot in BLOCKS:
            for s in sampler.random_sample(n, seed=rng.getrandbits(64)):
                records.append(
                    dict(
                        city=city,
                        road=road,
                        slot=slot,
                        site=s.segment_id,
                        osm_id=int(s.osm_id),
                        lat=s.start_lat,
                        lon=s.start_long,
                        heading=rng.choice([0, 90, 180, 270]),
                        pi=s.inclusion_prob,
                    )
                )
    d = pd.DataFrame(records)
    d["id"] = assignment_ids(d)
    return d


def standardize(obs, grid):
    """Rate among labeled sites, with explicit unsupported target mass."""
    cols = KEY + ["site"]
    if (
        obs[cols].isna().any().any()
        or not obs.y.dropna().isin([0, 1]).all()
        or grid.duplicated(KEY).any()
        or not (grid.weight > 0).all()
        or not np.isclose(grid.weight.sum(), 1)
    ):
        raise ValueError("Invalid observations or target")
    if len(obs.merge(grid[KEY], on=KEY)) != len(obs):
        raise ValueError("Observation outside target")
    sites = obs.groupby(cols).y.agg(
        y="mean", low=lambda y: y.fillna(0).mean(), high=lambda y: y.fillna(1).mean()
    )
    cells = sites.groupby(KEY).agg(
        sites=("y", "size"),
        labeled=("y", "count"),
        rate=("y", "mean"),
        low=("low", "mean"),
        high=("high", "mean"),
    )
    out = grid.merge(cells.reset_index(), on=KEY, how="left", validate="1:1")
    for k in ["sites", "labeled"]:
        out[k] = out[k].fillna(0).astype(int)
    support = out.loc[out.labeled > 0, "weight"].sum()
    contribution = (out.rate * out.weight).sum()
    return out, dict(
        observations=len(obs),
        readable=obs.y.count(),
        raw=obs.y.mean(),
        supported_mass=support,
        supported_rate=contribution / support if support else np.nan,
        standardized=contribution if (out.labeled > 0).all() else np.nan,
        missing_zero=(out.low.fillna(0) * out.weight).sum(),
        missing_one=(out.high.fillna(1) * out.weight).sum(),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("city", choices=CITIES)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("work/draw.csv"))
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    draw(frame(args.city), args.city, args.n, args.seed).to_csv(args.out, index=False)
