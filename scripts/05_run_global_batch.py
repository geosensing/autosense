"""run_mw_batch.py

Submit, poll, and collect Gemini Batch API jobs for the 9,997-image
mw_streetview manifest (keyed by location_id), using chunked resumable JSONL
uploads and persistent job-handle checkpoints.

Usage:
    python run_mw_batch.py submit --limit 20 --chunk-size 20
    python run_mw_batch.py status
    python run_mw_batch.py collect
    python run_mw_batch.py submit --chunk-size 1000
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import tempfile
import time
import urllib.request
from pathlib import Path

import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
LOGGER = logging.getLogger(__name__)

REPO = Path(__file__).resolve().parents[1]
GEOSENSING = REPO.parent
IMG_DIR = GEOSENSING / "streetsight" / "data" / "cities" / "google_images" / "images"
MANIFEST_PATH = REPO / "data" / "build" / "global_streetview_manifest.csv.gz"
PROMPT_PATH = REPO / "prompts" / "road_attributes.txt"
OUT_DIR = REPO / "data" / "extracted"
STATE_PATH = REPO / "work" / "global_batch_state.json"
RESULTS_PATH = OUT_DIR / "global_streetview_gemini.jsonl"

MODEL = "gemini-3.8-flash"
BASE_URL = "https://generativelanguage.googleapis.com/v1beta"
UPLOAD_URL = "https://generativelanguage.googleapis.com/upload/v1beta/files"
DOWNLOAD_URL = "https://generativelanguage.googleapis.com/download/v1beta"

# Batch API rates (50% off standard intro rate through Dec 31, 2026)
BATCH_IN_RATE = 0.375
BATCH_OUT_RATE = 1.875

RESPONSE_SCHEMA = {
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
}


def api_key() -> str:
    return os.environ["GEMINI_API_KEY"]


def load_state() -> dict:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {"model": MODEL, "prompt": str(PROMPT_PATH.name), "jobs": []}


def save_state(state: dict) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    tmp.replace(STATE_PATH)


def load_collected_ids() -> set[str]:
    if not RESULTS_PATH.exists():
        return set()
    ids = set()
    with RESULTS_PATH.open("r", encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                ids.add(json.loads(line)["location_id"])
    return ids


def upload_jsonl(path: Path, display_name: str) -> str:
    """Upload a JSONL file via Gemini resumable File API and return file_name."""
    num_bytes = path.stat().st_size
    init_req = urllib.request.Request(
        UPLOAD_URL,
        data=json.dumps({"file": {"display_name": display_name}}).encode("utf-8"),
        headers={
            "x-goog-api-key": api_key(),
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(num_bytes),
            "X-Goog-Upload-Header-Content-Type": "application/jsonl",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(init_req, timeout=60) as resp:
        upload_url = resp.headers["X-Goog-Upload-URL"]

    with path.open("rb") as fh:
        payload = fh.read()
    put_req = urllib.request.Request(
        upload_url,
        data=payload,
        headers={
            "Content-Length": str(num_bytes),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        method="POST",
    )
    with urllib.request.urlopen(put_req, timeout=600) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    return info["file"]["name"]


def create_batch(file_name: str, display_name: str) -> dict:
    url = f"{BASE_URL}/models/{MODEL}:batchGenerateContent"
    body = {
        "batch": {
            "display_name": display_name,
            "input_config": {"file_name": file_name},
        }
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"x-goog-api-key": api_key(), "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def get_batch(batch_name: str) -> dict:
    url = f"{BASE_URL}/{batch_name}"
    req = urllib.request.Request(url, headers={"x-goog-api-key": api_key()})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_file(file_name: str) -> str:
    url = f"{DOWNLOAD_URL}/{file_name}:download?alt=media"
    req = urllib.request.Request(url, headers={"x-goog-api-key": api_key()})
    with urllib.request.urlopen(req, timeout=600) as resp:
        return resp.read().decode("utf-8")


def write_chunk_jsonl(rows: pd.DataFrame, prompt_text: str, out_path: Path) -> None:
    gen_cfg = {
        "responseMimeType": "application/json",
        "responseSchema": RESPONSE_SCHEMA,
        "thinkingConfig": {"thinkingLevel": "LOW"},
        "temperature": 0.0,
        "maxOutputTokens": 2048,
    }
    with out_path.open("w", encoding="utf-8") as stream:
        for _, row in rows.iterrows():
            img_path = IMG_DIR / f"{row['location_id']}.jpg"
            img_b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
            line_obj = {
                "key": row["location_id"],
                "request": {
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt_text},
                                {
                                    "inline_data": {
                                        "mime_type": "image/jpeg",
                                        "data": img_b64,
                                    }
                                },
                            ]
                        }
                    ],
                    "generationConfig": gen_cfg,
                },
            }
            stream.write(json.dumps(line_obj) + "\n")


FAILED_STATES = {
    "JOB_STATE_FAILED",
    "JOB_STATE_CANCELLED",
    "JOB_STATE_EXPIRED",
    "BATCH_STATE_FAILED",
    "BATCH_STATE_CANCELLED",
    "BATCH_STATE_EXPIRED",
}
SUCCEEDED_STATES = {"JOB_STATE_SUCCEEDED", "BATCH_STATE_SUCCEEDED"}


def cmd_submit(limit: int | None, chunk_size: int) -> None:
    manifest = pd.read_csv(MANIFEST_PATH)
    prompt_text = PROMPT_PATH.read_text(encoding="utf-8").strip()
    state = load_state()

    already_submitted = set(load_collected_ids())
    for job in state["jobs"]:
        if job.get("state") not in FAILED_STATES:
            already_submitted.update(job.get("location_ids", []))

    pending = manifest[~manifest["location_id"].isin(already_submitted)].copy()
    if limit is not None:
        # Stratified sample across regions for small pilots
        if limit <= 50:
            pending = (
                pending.groupby("region", group_keys=False)
                .head(max(1, (limit + 5) // 6))
                .head(limit)
            )
        else:
            pending = pending.head(limit)

    if pending.empty:
        LOGGER.info(
            "No pending images to submit (already_submitted=%d)", len(already_submitted)
        )
        return

    LOGGER.info("Submitting %d images in chunks of %d", len(pending), chunk_size)
    n_chunks = (len(pending) + chunk_size - 1) // chunk_size

    with tempfile.TemporaryDirectory() as tmpdir:
        for i in range(n_chunks):
            chunk = pending.iloc[i * chunk_size : (i + 1) * chunk_size]
            chunk_idx = len(state["jobs"]) + 1
            display_name = f"mw_sv_{MODEL}_v2_chunk{chunk_idx:02d}"
            jsonl_path = Path(tmpdir) / f"{display_name}.jsonl"
            write_chunk_jsonl(chunk, prompt_text, jsonl_path)
            size_mb = jsonl_path.stat().st_size / (1024 * 1024)
            LOGGER.info(
                "Chunk %d/%d (%s): %d images, %.1f MB — uploading...",
                i + 1,
                n_chunks,
                display_name,
                len(chunk),
                size_mb,
            )
            file_name = upload_jsonl(jsonl_path, display_name)
            batch_resp = create_batch(file_name, display_name)
            batch_name = batch_resp["name"]
            job_state = batch_resp.get("metadata", {}).get("state", "JOB_STATE_PENDING")
            LOGGER.info("Submitted %s -> %s (%s)", display_name, batch_name, job_state)

            state["jobs"].append(
                {
                    "display_name": display_name,
                    "batch_name": batch_name,
                    "input_file": file_name,
                    "n_images": len(chunk),
                    "location_ids": chunk["location_id"].tolist(),
                    "submitted_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "state": job_state,
                    "collected": False,
                }
            )
            save_state(state)


def cmd_status() -> None:
    state = load_state()
    if not state["jobs"]:
        LOGGER.info("No batch jobs recorded.")
        return
    for job in state["jobs"]:
        if not job.get("collected"):
            info = get_batch(job["batch_name"])
            meta = info.get("metadata", {})
            job["state"] = meta.get("state", job.get("state"))
            if "output" in meta and "responsesFile" in meta["output"]:
                job["responses_file"] = meta["output"]["responsesFile"]
            elif "response" in info and "responsesFile" in info["response"]:
                job["responses_file"] = info["response"]["responsesFile"]
            stats = meta.get("batchStats", {})
            LOGGER.info(
                "%s | %s | n=%d | stats=%s | collected=%s",
                job["display_name"],
                job["state"],
                job["n_images"],
                stats,
                job["collected"],
            )
        else:
            LOGGER.info(
                "%s | %s | n=%d | collected=True",
                job["display_name"],
                job["state"],
                job["n_images"],
            )
    save_state(state)


def cmd_collect() -> None:
    state = load_state()
    collected_ids = load_collected_ids()
    total_new = 0
    total_err = 0
    total_cost = 0.0

    with RESULTS_PATH.open("a", encoding="utf-8") as stream:
        for job in state["jobs"]:
            if job.get("collected"):
                continue
            info = get_batch(job["batch_name"])
            meta = info.get("metadata", {})
            job["state"] = meta.get("state", job.get("state"))
            if job["state"] not in SUCCEEDED_STATES:
                LOGGER.info("Skipping %s (state=%s)", job["display_name"], job["state"])
                continue

            resp_file = meta.get("output", {}).get("responsesFile") or info.get(
                "response", {}
            ).get("responsesFile")
            if not resp_file:
                raise RuntimeError(
                    f"No responsesFile in succeeded job {job['batch_name']}: {info}"
                )

            raw_text = download_file(resp_file)
            job_ok = 0
            job_err = 0
            job_cost = 0.0
            for line in raw_text.splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                lid = obj["key"]
                if lid in collected_ids:
                    continue
                resp = obj.get("response", {})
                cands = resp.get("candidates", [])
                if not cands or cands[0].get("finishReason") != "STOP":
                    job_err += 1
                    continue
                text = cands[0]["content"]["parts"][0]["text"]
                parsed = json.loads(text)
                usage = resp.get("usageMetadata", {})
                in_tok = int(usage.get("promptTokenCount", 0))
                out_tok = int(usage.get("candidatesTokenCount", 0)) + int(
                    usage.get("thoughtsTokenCount", 0)
                )
                cost = (in_tok * BATCH_IN_RATE + out_tok * BATCH_OUT_RATE) / 1_000_000.0
                rec = {
                    "location_id": lid,
                    "model": MODEL,
                    "batch_name": job["batch_name"],
                    "in_tokens": in_tok,
                    "out_tokens": out_tok,
                    "cost_usd_batch": cost,
                    **parsed,
                }
                stream.write(json.dumps(rec) + "\n")
                collected_ids.add(lid)
                job_ok += 1
                job_cost += cost

            stream.flush()
            job["responses_file"] = resp_file
            job["collected"] = True
            job["collected_ok"] = job_ok
            job["collected_err"] = job_err
            job["cost_usd_batch"] = round(job_cost, 4)
            total_new += job_ok
            total_err += job_err
            total_cost += job_cost
            LOGGER.info(
                "Collected %s: ok=%d err=%d batch_cost=$%.4f",
                job["display_name"],
                job_ok,
                job_err,
                job_cost,
            )

    save_state(state)
    LOGGER.info(
        "Collection pass complete: new=%d err=%d batch_cost=$%.4f total_saved=%d",
        total_new,
        total_err,
        total_cost,
        len(collected_ids),
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--limit", type=int, default=None)
    p_sub.add_argument("--chunk-size", type=int, default=1000)
    sub.add_parser("status")
    sub.add_parser("collect")
    args = parser.parse_args()

    if args.cmd == "submit":
        cmd_submit(args.limit, args.chunk_size)
    elif args.cmd == "status":
        cmd_status()
    elif args.cmd == "collect":
        cmd_collect()


if __name__ == "__main__":
    main()
