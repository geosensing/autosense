"""Tests for the 82-city global Street View dataset and audit outputs."""

import gzip
import json
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
RELEASE_PATH = REPO / "data" / "release" / "global_streetview_road_attributes.csv.gz"
AUDIT_PATH = REPO / "data" / "extracted" / "streetsense_audit_gemini_3_8_flash.jsonl"
BATCH_RAW_PATH = REPO / "data" / "extracted" / "global_streetview_gemini.jsonl.gz"
PROMPT_PATH = REPO / "prompts" / "road_attributes.txt"

EXPECTED_RELEASE_COLS = [
    "location_id",
    "model",
    "is_road_view",
    "paved_sidewalk",
    "road_markings",
    "litter",
    "cracks",
    "potholes",
]


def test_release_table_schema_and_counts():
    df = pd.read_csv(RELEASE_PATH)
    assert list(df.columns) == EXPECTED_RELEASE_COLS
    assert len(df) == 9997
    assert df["location_id"].is_unique
    assert set(df["road_markings"].dropna()) <= {"clear", "not_clear", "none"}
    assert int(df["is_road_view"].sum()) == 9516


def test_extracted_batch_jsonl_matches_release():
    ids = set()
    with gzip.open(BATCH_RAW_PATH, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                ids.add(json.loads(line)["location_id"])
    df = pd.read_csv(RELEASE_PATH, usecols=["location_id"])
    assert ids == set(df["location_id"])


def test_audit_benchmark_output_complete():
    rows = [
        json.loads(line)
        for line in AUDIT_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(rows) == 302
    required = {
        "url_img0",
        "is_road_view",
        "paved_sidewalk",
        "road_markings",
        "litter",
        "cracks",
        "potholes",
    }
    for row in rows:
        assert required <= set(row.keys())
        assert row["road_markings"] in {"clear", "not_clear", "none"}


def test_prompt_present():
    text = PROMPT_PATH.read_text(encoding="utf-8").strip()
    assert len(text) > 100
    assert "road_markings" in text


def test_generated_tables_present():
    val = pd.read_csv(REPO / "tabs" / "validation.csv")
    reg = pd.read_csv(REPO / "tabs" / "regional_shares.csv")
    ps = pd.read_csv(REPO / "tabs" / "regional_poststrat.csv")
    assert len(val) == 5
    assert len(reg) == 7
    assert len(ps) == 6
    assert (
        int(reg.loc[reg["region"] == "All usable road views", "usable_views"].iloc[0])
        == 9516
    )
    assert int(ps["usable_views"].sum()) == 6504
    assert (REPO / "tabs" / "validation.tex").is_file()
    assert (REPO / "tabs" / "regional_shares.tex").is_file()
    assert (REPO / "tabs" / "regional_poststrat.tex").is_file()
    assert (REPO / "tabs" / "city_coverage_balance.csv").is_file()
    assert (REPO / "tabs" / "city_coverage_balance.tex").is_file()
    assert (REPO / "tabs" / "numbers.tex").is_file()
    assert (REPO / "figs" / "regional_poststrat.pdf").is_file()
    assert (REPO / "figs" / "coverage_and_road_tiers.pdf").is_file()
