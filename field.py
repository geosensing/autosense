"""Score new authorized, local field photographs against the full draw."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from analysis import metrics
from sampling import BLOCKS, CITIES, KEY, assignment_ids, frame, standardize, targets
from vision import MODEL, annotate


def reconcile(plan, observed, roads):
    if not plan.id.is_unique or plan.duplicated(["site", "slot"]).any():
        raise ValueError("Repeated assignment")
    if plan.id.isna().any() or not plan.id.eq(assignment_ids(plan)).fillna(False).all():
        raise ValueError("Assignment id does not match city, site and time block")
    grid = targets(roads, BLOCKS)
    counts = plan.groupby(KEY).size()
    if not (len(counts) == len(grid) and counts.nunique() == 1):
        raise ValueError("Expected the complete balanced draw")
    linked = plan.merge(
        roads.rename(columns={"segment_id": "site"}),
        on=["site", "road", "osm_id"],
        validate="m:1",
    )
    expected = counts.iloc[0] / plan.road.map(roads.road.value_counts())
    if (
        len(linked) != len(plan)
        or not np.allclose(plan.pi, expected, rtol=1e-9, atol=0)
        or not plan.heading.isin([0, 90, 180, 270]).all()
        or any(
            not np.allclose(linked[c + "_x"], linked[c + "_y"], atol=1e-8, rtol=0)
            for c in ["lat", "lon"]
        )
    ):
        raise ValueError("Frame or probability mismatch")
    if (
        not observed.id.isin(plan.id).all()
        or not observed.y.dropna().isin([0, 1]).all()
    ):
        raise ValueError("Unexpected id or human response")
    obs = observed[["id", "hour", "heading", "image", "y"]]
    data = plan.merge(
        obs,
        on="id",
        how="left",
        validate="1:1",
        suffixes=("", "_actual"),
        indicator=True,
    )
    actual = data[data._merge == "both"]
    slot = pd.cut(actual.hour, [8, 12, 16, 20], labels=BLOCKS, right=False)
    if (
        not slot.eq(actual.slot).all()
        or not actual.heading.eq(actual.heading_actual).fillna(False).all()
    ):
        raise ValueError("Capture outside assigned time or heading")
    return data, grid


def score(plan, observed, folder, out, model=None):
    city = plan.city.unique()
    if len(city) != 1 or city[0] not in CITIES:
        raise ValueError("Expected one supported city")
    data, grid = reconcile(plan, observed, frame(city[0]))
    out.mkdir(parents=True, exist_ok=True)
    cells, report = standardize(data, grid)
    cells.to_csv(out / "human_cells.csv", index=False)
    pd.DataFrame([report]).to_csv(out / "human_summary.csv", index=False)
    if not model:
        return
    if data.image.isna().all():
        raise ValueError("No field photos supplied")
    seen = set()
    data["vlm"] = np.nan
    for i, row in data.dropna(subset=["image"]).iterrows():
        path = (folder / row.image).resolve()
        if not path.is_relative_to(folder.resolve()):
            raise ValueError("Image outside input folder")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            raise ValueError("Reused image")
        seen.add(digest)
        with Image.open(path) as src:
            im = ImageOps.exif_transpose(src).convert("RGB")
            im.thumbnail((512, 512))
            data.loc[i, "vlm"] = annotate(im, model)
        data.loc[i, "sha256"] = digest
        data[["id", "sha256", "vlm"]].assign(model=model).to_csv(
            out / "machine.csv", index=False
        )
    test = data.dropna(subset=["y", "image"])
    pd.DataFrame([metrics(test.y, test.vlm)]).to_csv(out / "agreement.csv", index=False)
    _, machine = standardize(data.assign(y=data.vlm), grid)
    pd.DataFrame([machine]).to_csv(out / "machine_diagnostic.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", type=Path)
    parser.add_argument("responses", type=Path)
    parser.add_argument("--vlm", action="store_true")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", type=Path, default=Path("work/field"))
    a = parser.parse_args()
    score(
        pd.read_csv(a.plan),
        pd.read_csv(a.responses),
        a.responses.parent,
        a.out,
        a.model if a.vlm else None,
    )
