"""03_make_tables.py

Generate LaTeX (booktabs) and CSV tables for the manuscript directly from the
audit JSONL, the 8-column release CSV, and upstream mw_streetview/streetsense
metadata.

Outputs:
    tabs/validation.tex, tabs/validation.csv
    tabs/regional_shares.tex, tabs/regional_shares.csv
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
GEOSENSING = REPO.parent
STREETSENSE = GEOSENSING / "streetsense"
MW_DATA = GEOSENSING / "mw_streetview" / "data"

AUDIT_JSONL = REPO / "data" / "extracted" / "streetsense_audit_gemini_3_8_flash.jsonl"
RELEASE_CSV = REPO / "data" / "release" / "global_streetview_road_attributes.csv.gz"
TABS_DIR = REPO / "tabs"


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    po = float((a == b).mean())
    pe = float(a.mean() * b.mean() + (1.0 - a.mean()) * (1.0 - b.mean()))
    return 0.0 if pe >= 1.0 else (po - pe) / (1.0 - pe)


def build_validation_table() -> pd.DataFrame:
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
            rows.append(
                {
                    "url_img0": r["url_img0"],
                    "clear_markings": r["clear markings"] == 1,
                    "paved_sidewalk": r["sidewalk"] == 1,
                    "litter": r["Litter"] == 1,
                    "cracks": r["cracks"] == 1,
                    "potholes": r["pothole"] == 1,
                }
            )
    kim = pd.DataFrame(rows).drop_duplicates(subset=["url_img0"])
    preds = pd.DataFrame(
        [
            json.loads(line)
            for line in AUDIT_JSONL.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    )
    joined = kim.merge(preds, on="url_img0", suffixes=("_kim", "_mod"), validate="1:1")
    joined["clear_markings_mod"] = joined["road_markings"] == "clear"

    specs = [
        ("Clear road markings", "clear_markings", "clear_markings_mod"),
        ("Paved sidewalk", "paved_sidewalk_kim", "paved_sidewalk_mod"),
        ("Noticeable litter", "litter_kim", "litter_mod"),
        ("Surface cracks", "cracks_kim", "cracks_mod"),
        ("Potholes", "potholes_kim", "potholes_mod"),
    ]
    out = []
    for label, kcol, mcol in specs:
        out.append(
            {
                "attribute": label,
                "n": len(joined),
                "agreement_pct": round(
                    100.0 * float((joined[kcol] == joined[mcol]).mean()), 1
                ),
                "kappa": round(cohen_kappa(joined[kcol], joined[mcol]), 2),
                "manual_pct": round(100.0 * float(joined[kcol].mean()), 1),
                "model_pct": round(100.0 * float(joined[mcol].mean()), 1),
            }
        )
    return pd.DataFrame(out)


def write_validation_tex(df: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Validation of \texttt{gemini-3.8-flash} against the "
        r"302-image manual audit}",
        r"\label{tab:validation}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Attribute & Agreement (\%) & Cohen's $\kappa$ "
        r"& Manual (\%) & Model (\%) \\",
        r"\midrule",
    ]
    for _, r in df.iterrows():
        lines.append(
            f"{r['attribute']} & {r['agreement_pct']:.1f} & {r['kappa']:.2f} & "
            f"{r['manual_pct']:.1f} & {r['model_pct']:.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            r"\par\smallskip\footnotesize\emph{Note:} $N = 302$ Google Street "
            r"View frames audited by hand in Bangkok, Jakarta, and Lagos "
            r"(\texttt{streetsense/data/raw/ko/}). Model predictions use "
            r"\texttt{prompts/road\_attributes.txt}.",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_regional_table() -> pd.DataFrame:
    attrs = pd.read_csv(RELEASE_CSV)
    locs = pd.read_csv(MW_DATA / "locations.csv.gz", usecols=["location_id", "region"])
    df = attrs.merge(locs, on="location_id", how="left", validate="1:1")
    usable = df[df["is_road_view"]].copy()
    usable["clear_markings"] = usable["road_markings"] == "clear"

    def summarize(group: pd.DataFrame, name: str) -> dict:
        return {
            "region": name,
            "usable_views": len(group),
            "paved_sidewalk_pct": round(
                100.0 * float(group["paved_sidewalk"].mean()), 1
            ),
            "clear_markings_pct": round(
                100.0 * float(group["clear_markings"].mean()), 1
            ),
            "litter_pct": round(100.0 * float(group["litter"].mean()), 1),
            "cracks_pct": round(100.0 * float(group["cracks"].mean()), 1),
            "potholes_pct": round(100.0 * float(group["potholes"].mean()), 1),
        }

    rows = [summarize(g, reg) for reg, g in usable.groupby("region")]
    rows.sort(key=lambda r: -r["paved_sidewalk_pct"])
    rows.append(summarize(usable, "All usable road views"))
    return pd.DataFrame(rows)


def escape_tex(text: str) -> str:
    return text.replace("&", r"\&")


def write_regional_tex(df: pd.DataFrame, path: Path) -> None:
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Unweighted road-attribute shares across 9,516 usable "
        r"Street View frames in 82 cities}",
        r"\label{tab:regional_shares}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Region & Usable views & Sidewalk (\%) & Clear markings (\%) "
        r"& Litter (\%) & Cracks (\%) & Potholes (\%) \\",
        r"\midrule",
    ]
    for i, (_, r) in enumerate(df.iterrows()):
        if i == len(df) - 1:
            lines.append(r"\midrule")
        lines.append(
            f"{escape_tex(r['region'])} & {int(r['usable_views']):,} & "
            f"{r['paved_sidewalk_pct']:.1f} & {r['clear_markings_pct']:.1f} & "
            f"{r['litter_pct']:.1f} & {r['cracks_pct']:.1f} & "
            f"{r['potholes_pct']:.1f} \\\\"
        )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\par\smallskip\footnotesize\emph{Note:} Unweighted shares among "
            r"$N = 9{,}516$ usable road views out of 9,997 Google Street View "
            r"images (481 non-road views excluded) joined 1-to-1 on "
            r"\texttt{location\_id} to "
            r"\texttt{mw\_streetview/data/locations.csv.gz}.",
            r"\end{table}",
        ]
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABS_DIR.mkdir(parents=True, exist_ok=True)
    val = build_validation_table()
    val.to_csv(TABS_DIR / "validation.csv", index=False)
    write_validation_tex(val, TABS_DIR / "validation.tex")

    reg = build_regional_table()
    reg.to_csv(TABS_DIR / "regional_shares.csv", index=False)
    write_regional_tex(reg, TABS_DIR / "regional_shares.tex")
    print("Wrote tabs/validation.{csv,tex} and tabs/regional_shares.{csv,tex}")


if __name__ == "__main__":
    main()
