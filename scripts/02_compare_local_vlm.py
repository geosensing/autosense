"""Publish aggregate checks only. Keep image keys and predictions local."""

from pathlib import Path

import pandas as pd

from autosense.analysis import metrics


def compare():
    data = pd.read_csv("work/qwen/predictions.csv").rename(columns={"vlm": "qwen"})
    other = pd.read_csv("work/smol/predictions.csv")
    joined = data.merge(
        other[["digest", "y", "vlm"]], on=["digest", "y"], validate="1:1"
    )
    if len(joined) != len(data) or len(data) != len(other):
        raise ValueError("Unequal evaluation sets")
    joined = joined.rename(columns={"vlm": "smol"})
    rows = []
    for name in ["constant", "visual", "smol", "qwen"]:
        rows.append(
            dict(
                model=name,
                frames=len(joined),
                videos=joined.video.nunique(),
                **metrics(joined.y, joined[name]),
            )
        )
    Path("tabs").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("tabs/vision.csv", index=False)


if __name__ == "__main__":
    compare()
