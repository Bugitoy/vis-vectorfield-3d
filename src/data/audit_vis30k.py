"""Step 1.1: Fetch VIS30K / VisImageNavigator metadata and audit typology label coverage.

Saves a machine-readable JSON audit to results/vis30k_label_audit.json so we know
exact labeled counts before relying on typology tags for similarity evaluation.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd
import requests

CSV_URL = (
    "https://raw.githubusercontent.com/VisImageNavigator/"
    "VisImageNavigator.github.io/master/public/dataset/"
    "vispubData30_updated_20261012.csv"
)
CSV_LOCAL = Path("data/vis30k/vispubData30_updated_20261012.csv")
AUDIT_OUT = Path("results/vis30k_label_audit.json")

FIGURE_CODES = {-1, 7, 8, 9, 10, 11, 12, 13, 14, 15, 17, 50, 51, 100}
TABLE_CODES = {16}
ALGO_CODES = {18}
EQUA_CODES = {19}

FLOW_REGEX = re.compile(
    r"\b(?:vector\s*field|stream\s*line|streamline|stream\s*tube|streamtube|"
    r"stream\s*ribbon|flow\s*field|flow\s*visual|fluid\s*flow|flow\s*topology|"
    r"velocity\s*field|vortex|vortices|turbulen|glyph|lic\b|line\s*integral\s*convolution|"
    r"blood\s*flow|stent|hemodynamic|wind\s*field|advection)\b",
    re.IGNORECASE,
)


def ensure_csv(csv_path: Path = CSV_LOCAL) -> Path:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    if csv_path.exists() and csv_path.stat().st_size > 1_000_000:
        return csv_path
    print(f"Downloading VisImageNavigator metadata CSV -> {csv_path} ...")
    with requests.get(CSV_URL, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with csv_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1 << 16):
                if chunk:
                    f.write(chunk)
    print(f"Downloaded {csv_path.stat().st_size / (1024**2):.1f} MB")
    return csv_path


def parse_semicolon_labels(val: object) -> list[str]:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return []
    text = str(val).strip()
    if not text or text.lower() in {"na", "nan", "none", "null"}:
        return []
    return [tok.strip() for tok in text.split(";") if tok.strip() and tok.strip().lower() != "na"]


def classify_item_kind(vis_type: object) -> str:
    try:
        code = int(float(vis_type))
    except (ValueError, TypeError):
        return "other"
    if code in FIGURE_CODES:
        return "figure"
    if code in TABLE_CODES:
        return "table"
    if code in ALGO_CODES:
        return "algorithm"
    if code in EQUA_CODES:
        return "equation"
    return f"unknown_{code}"


def run_audit(csv_path: Path = CSV_LOCAL, out_path: Path = AUDIT_OUT) -> dict:
    ensure_csv(csv_path)
    df = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)

    df["item_kind"] = df["vis_type"].apply(classify_item_kind)
    df["enc_list"] = df["encoding_type"].apply(parse_semicolon_labels)
    df["dim_list"] = df["dim_type"].apply(parse_semicolon_labels)
    df["has_enc_label"] = df["enc_list"].map(len) > 0
    df["has_dim_label"] = df["dim_list"].map(len) > 0

    figs = df[df["item_kind"] == "figure"].copy()

    enc_counter: Counter[str] = Counter()
    for labels in figs["enc_list"]:
        enc_counter.update(labels)

    dim_counter: Counter[str] = Counter()
    for labels in figs["dim_list"]:
        dim_counter.update(labels)

    is_3d = figs["dim_list"].apply(lambda xs: any(x.lower() == "3d" for x in xs))
    figs_3d = figs[is_3d]

    text_blob = (
        figs["Paper Title"].fillna("").astype(str)
        + " "
        + figs["Keywords Author"].fillna("").astype(str)
    )
    is_flow_paper = text_blob.str.contains(FLOW_REGEX)

    has_url = figs["url"].fillna("").astype(str).str.startswith("http")

    years = pd.to_numeric(df["Year"], errors="coerce").dropna().astype(int)
    labeled_years = pd.to_numeric(figs.loc[figs["has_enc_label"], "Year"], errors="coerce").dropna().astype(int)

    audit = {
        "source_csv": CSV_URL,
        "total_rows": int(len(df)),
        "year_range_all": [int(years.min()), int(years.max())] if len(years) else [],
        "item_kind_counts": {k: int(v) for k, v in df["item_kind"].value_counts().items()},
        "figures_total": int(len(figs)),
        "figures_with_http_url": int(has_url.sum()),
        "figures_by_conference": {
            str(k): int(v) for k, v in figs["Conference"].fillna("NA").value_counts().items()
        },
        "typology_coverage_on_figures": {
            "with_encoding_label": int(figs["has_enc_label"].sum()),
            "with_dim_label": int(figs["has_dim_label"].sum()),
            "with_both_enc_and_dim": int((figs["has_enc_label"] & figs["has_dim_label"]).sum()),
            "labeled_fraction_of_figures": round(float(figs["has_enc_label"].mean()), 4),
            "labeled_year_range": (
                [int(labeled_years.min()), int(labeled_years.max())] if len(labeled_years) else []
            ),
            "labeled_by_conference": {
                str(k): int(v)
                for k, v in figs.loc[figs["has_enc_label"], "Conference"]
                .fillna("NA")
                .value_counts()
                .items()
            },
        },
        "encoding_type_counts": dict(enc_counter.most_common()),
        "dim_type_counts": dict(dim_counter.most_common()),
        "figures_3d_total": int(len(figs_3d)),
        "figures_3d_by_conference": {
            str(k): int(v) for k, v in figs_3d["Conference"].fillna("NA").value_counts().items()
        },
        "flow_vector_field_paper_figures": {
            "total_matching_figures": int(is_flow_paper.sum()),
            "labeled_matching_figures": int((is_flow_paper & figs["has_enc_label"]).sum()),
            "labeled_3d_matching_figures": int((is_flow_paper & is_3d).sum()),
        },
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("\n=== VIS30K / VisImageNavigator Label-Coverage Audit ===")
    print(f"Total rows (1990-2025): {audit['total_rows']:,}  | Years: {audit['year_range_all']}")
    print(f"Item kinds:             {audit['item_kind_counts']}")
    print(f"Figures total:          {audit['figures_total']:,}  (with HTTP URL: {audit['figures_with_http_url']:,})")
    cov = audit["typology_coverage_on_figures"]
    print(
        f"Typology labeled figs:  {cov['with_encoding_label']:,} encoding / "
        f"{cov['with_dim_label']:,} dim / {cov['with_both_enc_and_dim']:,} both "
        f"({cov['labeled_fraction_of_figures']*100:.1f}% of figures, years {cov['labeled_year_range']})"
    )
    print(f"Dim counts:             {audit['dim_type_counts']}")
    print(f"Encoding counts:        {audit['encoding_type_counts']}")
    print(f"3D figures total:       {audit['figures_3d_total']:,} | By conf: {audit['figures_3d_by_conference']}")
    print(f"Flow/vector candidates: {audit['flow_vector_field_paper_figures']}")
    print(f"Saved audit -> {out_path}")
    return audit


if __name__ == "__main__":
    run_audit()
