"""Reconcile human labels and estimate descriptive road-by-time scenarios."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder

from autosense.labels import BIKE, LABELS, bike_labels, exports, verify_views
from autosense.sampling import (
    BLOCKS,
    CITIES,
    KEY,
    ROADS,
    ROOT,
    frame,
    standardize,
    targets,
)

OUT = Path("tabs")
YEARS = (2021, 2022, 2024, 2025)


def street():
    v = pd.read_csv(ROOT / "notebooks/outputs/v2/analysis_views.csv")
    s = pd.read_csv(ROOT / "data/samples/random_sample_4500.csv")
    cover = pd.read_csv(ROOT / "data/coverage/random_sample_coverage.csv")
    if (
        not set(v.footpath.dropna()) <= set(LABELS)
        or v.duplicated(["location_id", "heading"]).any()
        or not v.task_id.is_unique
        or not s.location_id.is_unique
        or s.duplicated(["city", "segment_id"]).any()
    ):
        raise ValueError("Unknown label or duplicate StreetSight key")
    linked = s.merge(cover, on=["location_id", "city"], validate="1:1")
    keys = ["city", "location_id", "segment_id", "osm_type", "capture_date", "pano_id"]
    if len(linked) != len(s) or len(
        v.merge(linked[linked.has_coverage], on=keys, validate="m:1")
    ) != len(v):
        raise ValueError("Coverage, sample and views disagree")
    verify_views(v)
    v["y"] = v.footpath.map(LABELS)
    v["slot"] = pd.to_datetime(v.capture_date, format="%Y-%m").dt.year
    v["cluster"] = v.pano_id
    return v.rename(columns={"osm_type": "road", "location_id": "site"}), s, cover


def bike(city):
    d = bike_labels(city.lower().replace(" ", "_"))
    if (
        not d.image.is_unique
        or not d.task_id.is_unique
        or not d.footpath.dropna().isin([True, False]).all()
    ):
        raise ValueError("Invalid Bikecam labels")

    d["road"] = d.osm_highway.where(
        d.gps_valid & ~d.gps_out_of_bounds & d.osm_distance_m.between(0, 50)
    )
    d["slot"] = pd.cut(
        d.frame_hour, [8, 12, 16, 20], labels=BLOCKS, right=False
    ).astype("str")
    d["site"] = d.task_id
    d["cluster"] = d.canonical_video_id
    d["city"] = city
    return d


def cluster_error(d, cells):
    # Linearize the weighted mean around each cell mean, then sum scores
    # within panorama or video to allow repeated, correlated observations.
    obs = d.dropna(subset=["y"])
    if obs.cluster.isna().any() or obs.groupby("site").cluster.nunique().gt(1).any():
        raise ValueError("Inconsistent dependence groups")
    by = obs.groupby(KEY + ["site", "cluster"]).y.mean().reset_index()
    joined = by.merge(cells, on=KEY, validate="m:1")
    mass = cells.loc[cells.labeled > 0, "weight"].sum()
    scores = joined.weight * (joined.y - joined.rate) / joined.labeled / mass
    sums = scores.groupby(joined.cluster).sum()
    g = len(sums)
    if g < 2 or by.groupby(KEY).cluster.nunique().min() < 2:
        return g, np.nan
    return g, np.sqrt((sums * sums).sum() * g / (g - 1))


def metrics(y, score):
    ok = score.notna()
    y = y[ok]
    p = score[ok]
    pos = p >= 0.5
    return dict(
        scored=len(y),
        abstain=int((~ok).sum()),
        truth=y.mean(),
        predicted=p.mean(),
        bias=(p - y).mean(),
        brier=((p - y) ** 2).mean(),
        sensitivity=pos[y == 1].mean(),
        specificity=(~pos[y == 0]).mean(),
        tp=int((pos & (y == 1)).sum()),
        tn=int((~pos & (y == 0)).sum()),
    )


def transfer(bikes):
    # Keep every readable label. Missing road and hour form explicit levels.
    d = pd.concat(bikes, ignore_index=True).dropna(subset=["y"])
    x = d[KEY].fillna("unknown")
    rows = []
    for city in sorted(d.city.unique()):
        test = d.city == city
        enc = OneHotEncoder(handle_unknown="ignore")
        train = enc.fit_transform(x[~test])
        model = LogisticRegression(max_iter=1000).fit(train, d.y[~test])
        y = d.y[test]
        for name, p in [
            ("constant", d.y[~test].mean()),
            ("road_hour", model.predict_proba(enc.transform(x[test]))[:, 1]),
        ]:
            rows.append(
                dict(city=city, model=name, **metrics(y, pd.Series(p, index=y.index)))
            )
    return pd.DataFrame(rows)


def summarize():
    OUT.mkdir(exist_ok=True)
    views, sample, cover = street()
    bikes = [bike(c) for c in (*CITIES, "Bangalore")]
    transfer(bikes).to_csv(OUT / "city_holdout.csv", index=False)
    summary = []
    grids = []
    funnel = []
    for city, b in zip((*CITIES, "Bangalore"), bikes):
        source = [("Bikecam", b, BLOCKS)]
        roads = None
        if city in CITIES:
            roads = frame(city)
            s = sample[sample.city == city]
            linked = s.merge(roads, on="segment_id", validate="1:1")
            if (
                len(linked) != len(s)
                or not linked.osm_type.eq(linked.road).all()
                or any(
                    (linked[c + "_x"] - linked[c + "_y"]).abs().max() > 1e-8
                    for c in ["lat", "lon"]
                )
            ):
                raise ValueError("OSM frame mismatch")
            source.append(("StreetSight", views[views.city == city], YEARS))
        for name, d, slots in source:
            keep = d.road.isin(ROADS) & d.slot.isin(slots)
            use = d[keep]
            info = dict(city=city, source=name)
            funnel.append(
                dict(
                    **info,
                    views=len(d),
                    blank=int(
                        (d.answer if name == "Bikecam" else d.footpath).isna().sum()
                    ),
                    positive=d.y.sum(),
                    readable=d.y.count(),
                    target_views=len(use) if roads is not None else None,
                    frame_segments=len(roads) if roads is not None else None,
                    sampled=len(s) if name == "StreetSight" else None,
                    covered=(
                        cover.loc[cover.city == city, "has_coverage"].sum()
                        if name == "StreetSight"
                        else None
                    ),
                )
            )
            if roads is None:
                continue
            cells, stats = standardize(use, targets(roads, slots))
            original = use.answer if name == "Bikecam" else use.footpath
            blank_zero = use.assign(y=use.y.mask(original.isna(), 0))
            _, alt = standardize(blank_zero, targets(roads, slots))
            stats["blank_zero_support"] = alt["supported_mass"]
            stats["blank_zero_rate"] = alt["supported_rate"]
            groups, se = cluster_error(use, cells)
            grids.append(cells.assign(**info))
            summary.append(dict(**info, **stats, groups=groups, conditional_se=se))
    pd.DataFrame(funnel).to_csv(OUT / "coverage.csv", index=False)
    pd.concat(grids).to_csv(OUT / "cells.csv", index=False)
    pd.DataFrame(summary).to_csv(OUT / "estimates.csv", index=False)
    inputs = [
        ROOT / "notebooks/outputs/v2/analysis_views.csv",
        ROOT / "data/samples/random_sample_4500.csv",
        ROOT / "data/coverage/random_sample_coverage.csv",
        *sorted((ROOT / "data/roads").glob("*_roads.csv")),
        *sorted(BIKE.glob("*/analysis_data.parquet")),
        BIKE / "mumbai/validation_sample.csv",
        BIKE / "mumbai/validation_batch_input.jsonl",
    ]
    blobs = [
        (name, oid)
        for city in bikes
        for name, oid in exports(city.city.iloc[0].lower().replace(" ", "_"))
    ]
    pd.DataFrame(blobs, columns=["bikecam_export", "git_blob"]).to_csv(
        OUT / "exports.csv", index=False
    )
    with (OUT / "inputs.sha256").open("w") as fp:
        for path in inputs:
            with path.open("rb") as src:
                print(
                    hashlib.file_digest(src, "sha256").hexdigest(),
                    path,
                    sep="  ",
                    file=fp,
                )


if __name__ == "__main__":
    summarize()
