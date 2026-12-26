"""Recover explicit answers, independent of downstream zero filling."""

import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

BIKE = Path("../mw_bikecam_india/data")
LABELS = {"Paved": 1, "Paved - Blocked": 1, "No sidewalk": 0, "Not visible": np.nan}


def git(*args):
    return subprocess.check_output(
        ["git", "--no-lazy-fetch", "-C", str(BIKE.parent), *args]
    )


def exports(city):
    files = (
        git("ls-tree", "-r", "HEAD", f"data/{city}/labelstudio").decode().splitlines()
    )
    for line in files:
        info, name = line.split("\t")
        if name.endswith(".json"):
            yield name, info.split()[2]


def answers(tasks):
    for task in tasks:
        for a in task["annotations"]:
            values = [
                r["value"]["taxonomy"]
                for r in a["result"]
                if r["from_name"] == "footpath"
            ]
            if not values:
                value = None
            else:
                if len(values) != 1 or len(values[0]) != 1 or len(values[0][0]) != 1:
                    raise ValueError("Ambiguous sidewalk label")
                value = values[0][0][0]
            yield task["id"], a["id"], value


def bike_labels(city):
    d = pd.read_parquet(BIKE / city / "analysis_data.parquet")
    rows = []
    for _, blob in sorted(exports(city), key=lambda pair: "5-29-" in pair[0]):
        rows.extend(answers(json.loads(git("cat-file", "blob", blob))))
    raw = pd.DataFrame(rows, columns=["task_id", "annotation_id", "answer"])
    # The June Delhi file takes precedence over its May snapshot.
    raw = raw.drop_duplicates(["task_id", "annotation_id"], keep="first")
    out = d.merge(
        raw, how="left", on=["task_id", "annotation_id"], validate="1:1", indicator=True
    )
    if not out._merge.eq("both").all() or not set(out.answer.dropna()) <= set(LABELS):
        raise ValueError("Unresolved human response")
    out["y"] = out.answer.map(LABELS)
    if (out.y.notna() & out.footpath.astype(float).ne(out.y)).any():
        raise ValueError("Explicit labels disagree with export")
    return out


def verify_views(views):
    blob = "3c58af3823ff44978f9b7e9c65025ddfc4d7412e"
    data = subprocess.check_output(
        ["git", "--no-lazy-fetch", "-C", "../streetsight", "cat-file", "blob", blob]
    )
    raw = pd.DataFrame(
        answers(json.loads(data)), columns=["task_id", "annotation_id", "answer"]
    )
    merged = views.merge(raw, on=["task_id", "annotation_id"], validate="1:1")
    if (
        len(merged) != len(views)
        or not merged.answer.fillna("-").eq(merged.footpath.fillna("-")).all()
    ):
        raise ValueError("StreetSight annotation mismatch")
