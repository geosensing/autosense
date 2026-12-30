"""benchmark_kim.py

Benchmark vision models (Gemini / OpenAI) on Kim's 300-image manual audit from
streetsense, enforcing a strict spending cap and per-image JSONL checkpointing.

Usage:
    python benchmark_kim.py --model gemini-3.5-flash-lite --stage pilot --cap-usd 0.25
    python benchmark_kim.py --model gemini-3.5-flash-lite --stage full --cap-usd 2.00
    python benchmark_kim.py --model gpt-5-mini --stage pilot --cap-usd 0.25
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
GEOSENSING = REPO.parent
STREETSENSE = GEOSENSING / "streetsense"
PROMPT = (REPO / "prompts" / "road_attributes.txt").read_text(encoding="utf-8").strip()

# Standard USD per 1M tokens (input, output)
PRICING = {
    "gemini-3.5-flash-lite": (0.30, 2.50),
    "gemini-3.5-flash": (0.75, 3.75),
    "gemini-3.8-flash": (0.75, 3.75),
    "gpt-5-mini": (0.25, 2.00),
    "gpt-4.1-mini": (0.40, 1.60),
}

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "is_road_view": {"type": "boolean"},
        "paved_sidewalk": {"type": "boolean"},
        "road_markings": {"type": "string", "enum": ["clear", "not_clear", "none"]},
        "litter": {"type": "boolean"},
        "cracks": {"type": "boolean"},
        "potholes": {"type": "boolean"},
    },
    "required": [
        "is_road_view",
        "paved_sidewalk",
        "road_markings",
        "litter",
        "cracks",
        "potholes",
    ],
    "additionalProperties": False,
}


def load_kim_audit() -> pd.DataFrame:
    """Load Kim's 300-image audit joined to local archive JPEGs."""
    rows = []
    for city in ("bangkok", "jakarta", "lagos"):
        ko = pd.read_csv(STREETSENSE / "data" / "raw" / "ko" / f"ko_{city}.csv")
        meta = pd.read_csv(
            STREETSENSE / "data" / "raw" / "google_street_view_metadata" / f"{city}.csv"
        )
        meta["idx"] = meta["url_img0"].map(
            lambda s: int(re.search(r"(\d+)\.jpg$", s).group(1))
        )
        ko["idx"] = pd.to_numeric(ko["url"], errors="coerce")
        ko = ko.dropna(subset=["idx"]).copy()
        ko["idx"] = ko["idx"].astype(int)
        merged = ko.merge(meta[["idx", "url_img0"]], on="idx", how="inner")
        for _, r in merged.iterrows():
            img_path = (
                STREETSENSE / "outputs" / "muse" / "archive_images" / r["url_img0"]
            )
            if not img_path.is_file():
                continue
            rows.append(
                {
                    "city": city,
                    "url_img0": r["url_img0"],
                    "image_path": str(img_path),
                    "potholes": r["pothole"] == 1,
                    "cracks": r["cracks"] == 1,
                    "clear_markings": r["clear markings"] == 1,
                    "litter": r["Litter"] == 1,
                    "paved_sidewalk": r["sidewalk"] == 1,
                }
            )
    return (
        pd.DataFrame(rows).drop_duplicates(subset=["url_img0"]).reset_index(drop=True)
    )


def select_pilot(df: pd.DataFrame) -> pd.DataFrame:
    """Select 12 stratified images (4 per city: 2 Kim pothole-positive, 2 negative)."""
    parts = []
    for city in ("bangkok", "jakarta", "lagos"):
        sub = df[df["city"] == city]
        pos = sub[sub["potholes"]].head(2)
        neg = sub[~sub["potholes"]].head(2)
        parts.extend([pos, neg])
    return pd.concat(parts, ignore_index=True)


def call_gemini(model: str, image_b64: str, prompt: str) -> tuple[dict, int, int]:
    api_key = os.environ["GEMINI_API_KEY"]
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{model}:generateContent?key={api_key}"
    )
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/jpeg", "data": image_b64}},
                ]
            }
        ],
        "generationConfig": {
            "responseMimeType": "application/json",
            "responseSchema": {
                k: v for k, v in JSON_SCHEMA.items() if k != "additionalProperties"
            },
            "thinkingConfig": {"thinkingLevel": "LOW"},
            "temperature": 0.0,
            "maxOutputTokens": 2048,
        },
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    cand = data["candidates"][0]
    if cand.get("finishReason") != "STOP":
        raise RuntimeError(f"Non-STOP finishReason: {cand.get('finishReason')}")
    text = cand["content"]["parts"][0]["text"]
    usage = data.get("usageMetadata", {})
    in_tok = int(usage.get("promptTokenCount", 0))
    out_tok = int(usage.get("candidatesTokenCount", 0)) + int(
        usage.get("thoughtsTokenCount", 0)
    )
    return json.loads(text), in_tok, out_tok


def call_openai(model: str, image_b64: str, prompt: str) -> tuple[dict, int, int]:
    api_key = os.environ["OPENAI_API_KEY"]
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
                    },
                ],
            }
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "road_attributes",
                "strict": True,
                "schema": JSON_SCHEMA,
            },
        },
        "max_completion_tokens": 512,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    text = data["choices"][0]["message"]["content"]
    usage = data.get("usage", {})
    return (
        json.loads(text),
        int(usage.get("prompt_tokens", 0)),
        int(usage.get("completion_tokens", 0)),
    )


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean()))
    return 0.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)


def evaluate(kim: pd.DataFrame, out_path: Path) -> None:
    preds = pd.DataFrame(
        [
            json.loads(line)
            for line in out_path.read_text(encoding="utf-8").splitlines()
            if line
        ]
    )
    joined = kim.merge(preds, on="url_img0", suffixes=("_kim", "_mod"))
    joined["clear_markings_mod"] = joined["road_markings"] == "clear"
    LOGGER.info("Evaluated %d images against Kim's manual audit:", len(joined))
    for feat, kcol, mcol in [
        ("Clear markings", "clear_markings", "clear_markings_mod"),
        ("Paved sidewalk", "paved_sidewalk_kim", "paved_sidewalk_mod"),
        ("Litter", "litter_kim", "litter_mod"),
        ("Cracks", "cracks_kim", "cracks_mod"),
        ("Potholes", "potholes_kim", "potholes_mod"),
    ]:
        agree = 100.0 * float((joined[kcol] == joined[mcol]).mean())
        kap = cohen_kappa(joined[kcol], joined[mcol])
        LOGGER.info(
            "  %-15s agree=%5.1f%%  kappa=%.2f  (kim=%.1f%%, model=%.1f%%)",
            feat,
            agree,
            kap,
            100.0 * float(joined[kcol].mean()),
            100.0 * float(joined[mcol].mean()),
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=sorted(PRICING))
    parser.add_argument("--stage", required=True, choices=["pilot", "full"])
    parser.add_argument("--cap-usd", type=float, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--prompt", type=Path, default=REPO / "prompts" / "road_attributes.txt"
    )
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    prompt_text = args.prompt.read_text(encoding="utf-8").strip()
    kim = load_kim_audit()
    target = select_pilot(kim) if args.stage == "pilot" else kim

    out_dir = REPO / "data" / "extracted"
    out_dir.mkdir(parents=True, exist_ok=True)
    model_slug = args.model.replace("-", "_").replace(".", "_")
    suffix = f"_{args.tag}" if args.tag else ""
    out_path = out_dir / f"streetsense_audit_{model_slug}{suffix}.jsonl"

    done: set[str] = set()
    spent = 0.0
    if out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line:
                rec = json.loads(line)
                done.add(rec["url_img0"])
                spent += float(rec.get("cost_usd", 0.0))

    in_rate, out_rate = PRICING[args.model]
    is_gemini = args.model.startswith("gemini")

    LOGGER.info(
        "Model=%s stage=%s target=%d already_done=%d spent=$%.4f cap=$%.2f",
        args.model,
        args.stage,
        len(target),
        len(done),
        spent,
        args.cap_usd,
    )

    pending = [row for _, row in target.iterrows() if row["url_img0"] not in done]
    lock = threading.Lock()
    stop_event = threading.Event()

    def process_one(row: pd.Series) -> dict | None:
        if stop_event.is_set():
            return None
        img_b64 = base64.b64encode(Path(row["image_path"]).read_bytes()).decode("ascii")
        t0 = time.time()
        parsed, in_tok, out_tok = (
            call_gemini(args.model, img_b64, prompt_text)
            if is_gemini
            else call_openai(args.model, img_b64, prompt_text)
        )
        cost = (in_tok * in_rate + out_tok * out_rate) / 1_000_000.0
        return {
            "url_img0": row["url_img0"],
            "model": args.model,
            "in_tokens": in_tok,
            "out_tokens": out_tok,
            "cost_usd": cost,
            "latency_s": round(time.time() - t0, 2),
            **parsed,
        }

    workers = 1 if args.stage == "pilot" else max(1, args.workers)
    with out_path.open("a", encoding="utf-8") as stream:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(process_one, row): row["url_img0"] for row in pending
            }
            for fut in as_completed(futures):
                rec = fut.result()
                if rec is None:
                    continue
                with lock:
                    spent += rec["cost_usd"]
                    stream.write(json.dumps(rec) + "\n")
                    stream.flush()
                    done.add(rec["url_img0"])
                    if spent >= args.cap_usd:
                        stop_event.set()
                        raise RuntimeError(
                            f"Spending cap ${args.cap_usd:.2f} reached (${spent:.4f})"
                        )

    LOGGER.info("Finished %s (%s): total spent $%.4f", args.model, args.stage, spent)
    evaluate(kim, out_path)


if __name__ == "__main__":
    main()
