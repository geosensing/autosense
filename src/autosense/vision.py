"""Local-only inference and held-video evaluation of visible pavement."""

import argparse
import base64
import hashlib
import io
import json
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from PIL import Image
from skimage.feature import hog
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut

from autosense.labels import BIKE, bike_labels

PROMPT = (
    "Is there a visible paved sidewalk beside the road for pedestrians, "
    "even if blocked? Do not count the road or a dirt shoulder. "
    "Answer only Yes, No, or Unclear."
)
MODEL = "Qwen2.5-VL-3B-Instruct-Q4_K_M"
URL = "http://127.0.0.1:18742/v1/chat/completions"


def annotate(image, model=MODEL):
    buf = io.BytesIO()
    image.copy().save(buf, format="JPEG", quality=90)
    encoded = base64.b64encode(buf.getvalue()).decode()
    content = [
        {
            "type": "image_url",
            "image_url": {"url": "data:image/jpeg;base64," + encoded},
        },
        {"type": "text", "text": PROMPT},
    ]
    with requests.Session() as client:
        client.trust_env = False
        info = client.get(
            "http://127.0.0.1:18742/v1/models", timeout=10, allow_redirects=False
        )
        info.raise_for_status()
        if model not in {r["id"].removesuffix(".gguf") for r in info.json()["data"]}:
            raise ValueError("Start the specified model on localhost first")
        response = client.post(
            URL,
            json={
                "model": model,
                "temperature": 0,
                "max_tokens": 8,
                "messages": [{"role": "user", "content": content}],
            },
            timeout=90,
            allow_redirects=False,
        )
        response.raise_for_status()
        answer = response.json()["choices"][0]["message"]["content"]
    return {"yes": 1, "no": 0}.get(answer.strip().lower().rstrip("."))


def matched():
    folder = BIKE / "mumbai"
    old = pd.read_csv(folder / "validation_sample.csv", index_col=0)
    new = bike_labels("mumbai")
    keys = ["task_id", "image", "base_video_id"]
    if not old.index.is_unique or not old.image.is_unique:
        raise ValueError("Duplicate validation key")
    old["custom_id"] = old.index
    labels = (
        old[keys + ["custom_id", "resolved_path"]]
        .merge(new[keys + ["y"]], on=keys, validate="1:1")
        .set_index("custom_id")
    )
    seen = set()
    with (folder / "validation_batch_input.jsonl").open() as stream:
        for line in stream:
            req = json.loads(line)
            key = int(req["custom_id"])
            if key in seen or key not in old.index:
                raise ValueError("Unexpected image key")
            seen.add(key)
            if key not in labels.index or pd.isna(labels.at[key, "y"]):
                continue
            row = labels.loc[key]
            if Path(row.image).name != Path(row.resolved_path).name:
                raise ValueError("Image name mismatch")
            url = req["body"]["messages"][0]["content"][1]["image_url"]["url"]
            raw = base64.b64decode(url.split(",", 1)[1], validate=True)
            yield hashlib.sha256(raw).hexdigest(), raw, row
    if seen != set(old.index):
        raise ValueError("Incomplete image batch")


def features(image):
    rgb = np.asarray(image.resize((128, 96)), dtype=float) / 255
    edges = hog(rgb, pixels_per_cell=(16, 16), cells_per_block=(2, 2), channel_axis=2)
    return np.r_[edges, np.asarray(image.resize((8, 6))).ravel() / 255]


def combined(root, cache):
    """Resolve only unique image names across all mounted frame folders."""
    paths = defaultdict(list)
    for folder in (
        "frames",
        "frames_new",
        "annotation_frames",
        "annotation_frames_new",
        "bangalore_frames",
        "delhi_frames",
    ):
        for path in (root / folder).rglob("*.jpg"):
            paths[path.name].append(path)
    ledger = []
    for city in ["delhi", "bangalore", "mumbai", "navi_mumbai"]:
        data = bike_labels(city)
        explicit = data.dropna(subset=["y"])
        found = 0
        for row in explicit.itertuples():
            name = Path(row.image).name
            if row.image.startswith("upload/"):
                name = re.sub(r"^[a-fA-F0-9]{8}-", "", name)
            candidates = paths.get(name, [])
            if len(candidates) != 1:
                continue
            raw = candidates[0].read_bytes()
            found += 1
            yield hashlib.sha256(raw).hexdigest(), raw, row, city
        ledger.append(
            dict(city=city, frames=len(data), explicit=len(explicit), matched=found)
        )
    pd.DataFrame(ledger).to_csv(cache / "linkage.csv", index=False)
    if any(r["matched"] == 0 for r in ledger):
        raise ValueError("Missing city images. See linkage.csv before fitting.")


def run(cache, vlm, model_id=MODEL, root=None):
    rows = []
    vectors = []
    cache.mkdir(parents=True, exist_ok=True)
    source = (
        combined(root, cache) if root else ((*item, "mumbai") for item in matched())
    )
    for digest, raw, row, city in source:
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        image.thumbnail((512, 512))
        vectors.append(features(image))
        record = dict(digest=digest, video=row.base_video_id, y=int(row.y), city=city)
        if vlm:
            token = hashlib.sha256((model_id + PROMPT + digest).encode()).hexdigest()
            path = cache / f"{token}.json"
            if not path.exists():
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps(annotate(image, model_id)))
                tmp.replace(path)
            record["vlm"] = json.loads(path.read_text())
        rows.append(record)
    data = pd.DataFrame(rows)
    if data.digest.duplicated().any():
        raise ValueError("Repeated image")
    x = np.array(vectors)
    folds = (
        LeaveOneGroupOut().split(x, groups=data.city)
        if root
        else GroupKFold(5).split(x, groups=data.video)
    )
    for train, test in folds:
        model = LogisticRegression(max_iter=1000).fit(x[train], data.y.iloc[train])
        data.loc[test, "visual"] = model.predict_proba(x[test])[:, 1]
        data.loc[test, "constant"] = data.y.iloc[train].mean()
    data.to_csv(cache / "predictions.csv", index=False)
    if root:
        from autosense.analysis import metrics

        stats = [
            dict(city=c, model=m, **metrics(group.y, group[m]))
            for c, group in data.groupby("city")
            for m in ["constant", "visual"] + (["vlm"] if vlm else [])
        ]
        pd.DataFrame(stats).to_csv(cache / "holdout.csv", index=False)
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--vlm", action="store_true")
    parser.add_argument("--cache", type=Path, default=Path("work/vision"))

    parser.add_argument("--frames", type=Path)
    args = parser.parse_args()
    data = run(args.cache, args.vlm, args.model, args.frames)
    print(data.describe())
