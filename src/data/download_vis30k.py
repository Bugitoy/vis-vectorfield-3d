"""Step 1.1 / 2.1: Download a stratified pilot sample (or full set) of VIS30K figures.

Builds a validated manifest parquet file mapping every downloaded figure to its
local path, conference, year, paper metadata, and human-coded typology labels.

Examples:
    uv run python src/data/download_vis30k.py --sample 1000
    uv run python src/data/download_vis30k.py --all
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm

from src.data.audit_vis30k import (
    CSV_LOCAL,
    FLOW_REGEX,
    classify_item_kind,
    ensure_csv,
    parse_semicolon_labels,
)

IMAGES_DIR = Path("data/vis30k/images")
MANIFEST_PILOT = Path("data/vis30k/manifest_pilot.parquet")
MANIFEST_FULL = Path("data/vis30k/manifest_full.parquet")


def sanitize_filename(image_id: str, fallback_idx: int) -> str:
    clean = "".join(c if c.isalnum() or c in "._-" else "_" for c in str(image_id).strip())
    if not clean:
        clean = f"img_{fallback_idx:06d}"
    if not clean.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
        clean += ".png"
    return clean


def select_pilot_subset(figs: pd.DataFrame, sample_size: int, seed: int = 42) -> pd.DataFrame:
    """Stratified pilot sample ensuring strong flow/3D coverage + diverse 2D distractors."""
    if sample_size >= len(figs):
        return figs.copy()

    # Prefer rows with valid HTTP URLs
    pool = figs[figs["url"].fillna("").astype(str).str.startswith("http")].copy()
    pool = pool.drop_duplicates(subset=["image_id"]).reset_index(drop=True)

    # Bucket 1: Flow / vector-field paper figures (prioritizing 3D & labeled)
    n_flow = min(int(sample_size * 0.25), int(pool["is_flow_candidate"].sum()))
    flow_pool = pool[pool["is_flow_candidate"]].sort_values(
        by=["is_3d", "has_typology_label", "year"], ascending=[False, False, False]
    )
    # Sample deterministically from top 3D/labeled flow figures + general flow figures
    flow_3d = flow_pool[flow_pool["is_3d"]]
    flow_other = flow_pool[~flow_pool["is_3d"]]
    picked_flow = pd.concat(
        [
            flow_3d.sample(n=min(len(flow_3d), n_flow), random_state=seed),
            flow_other.sample(
                n=min(len(flow_other), max(0, n_flow - len(flow_3d))), random_state=seed
            ),
        ],
        ignore_index=True,
    )
    used_ids = set(picked_flow["image_id"])

    # Bucket 2: Remaining 3D labeled figures (surface-volume, glyph, line, etc.)
    rem = pool[~pool["image_id"].isin(used_ids)]
    n_3d = int(sample_size * 0.35)
    pool_3d = rem[rem["is_3d"] & rem["has_typology_label"]]
    picked_3d = pool_3d.sample(n=min(len(pool_3d), n_3d), random_state=seed)
    used_ids.update(picked_3d["image_id"])

    # Bucket 3: Diverse 2D labeled figures across conferences (realistic distractors for retrieval)
    rem = pool[~pool["image_id"].isin(used_ids)]
    n_left = max(0, sample_size - len(used_ids))
    pool_labeled_2d = rem[rem["has_typology_label"] & (~rem["is_3d"])]
    picked_2d = pool_labeled_2d.sample(n=min(len(pool_labeled_2d), n_left), random_state=seed)
    used_ids.update(picked_2d["image_id"])

    # Top up if needed from any remaining figures
    rem = pool[~pool["image_id"].isin(used_ids)]
    n_extra = max(0, sample_size - len(used_ids))
    picked_extra = (
        rem.sample(n=min(len(rem), n_extra), random_state=seed) if n_extra > 0 else rem.iloc[:0]
    )

    subset = pd.concat([picked_flow, picked_3d, picked_2d, picked_extra], ignore_index=True)
    return subset


def download_one(row_dict: dict, out_dir: Path, timeout: int = 20) -> dict | None:
    fname = sanitize_filename(row_dict["image_id"], row_dict["row_idx"])
    dest = out_dir / fname

    def validate_image(path: Path) -> tuple[int, int] | None:
        try:
            with Image.open(path) as im:
                im.verify()
            with Image.open(path) as im:
                return im.size
        except Exception:
            return None

    if dest.exists() and dest.stat().st_size > 256:
        dims = validate_image(dest)
        if dims is not None:
            row_dict["local_path"] = str(dest.as_posix())
            row_dict["img_width"], row_dict["img_height"] = dims
            return row_dict

    urls = [u for u in (row_dict.get("url", ""), row_dict.get("thumb_url", "")) if str(u).startswith("http")]
    for url in urls:
        for _attempt in range(2):
            try:
                r = requests.get(url, timeout=timeout)
                if r.status_code == 200 and len(r.content) > 256:
                    dest.write_bytes(r.content)
                    dims = validate_image(dest)
                    if dims is not None:
                        row_dict["local_path"] = str(dest.as_posix())
                        row_dict["img_width"], row_dict["img_height"] = dims
                        return row_dict
            except Exception:
                continue

    if dest.exists():
        dest.unlink(missing_ok=True)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Download VIS30K pilot or full figure dataset.")
    parser.add_argument("--sample", type=int, default=1000, help="Number of pilot figures to download.")
    parser.add_argument("--all", action="store_true", help="Download all figures (Pass 2).")
    parser.add_argument("--workers", type=int, default=16, help="Parallel download threads.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    csv_path = ensure_csv(CSV_LOCAL)
    df = pd.read_csv(csv_path, encoding="utf-8-sig", low_memory=False)
    df["item_kind"] = df["vis_type"].apply(classify_item_kind)
    figs = df[df["item_kind"] == "figure"].copy().reset_index(drop=True)

    figs["encoding_types"] = figs["encoding_type"].apply(parse_semicolon_labels)
    figs["dim_types"] = figs["dim_type"].apply(parse_semicolon_labels)
    figs["has_typology_label"] = figs["encoding_types"].map(len) > 0
    figs["is_3d"] = figs["dim_types"].apply(lambda xs: any(x.lower() == "3d" for x in xs))
    figs["year"] = pd.to_numeric(figs["Year"], errors="coerce").fillna(-1).astype(int)
    figs["conference"] = figs["Conference"].fillna("NA").astype(str)
    figs["paper_title"] = figs["Paper Title"].fillna("").astype(str)
    figs["keywords"] = figs["Keywords Author"].fillna("").astype(str)
    figs["paper_doi"] = figs["Paper DOI"].fillna("").astype(str)
    figs["image_id"] = figs["imageID"].fillna(figs["filename"]).astype(str)
    figs["url"] = figs["url"].fillna("").astype(str)
    figs["thumb_url"] = figs["thumb_url"].fillna("").astype(str)
    figs["is_flow_candidate"] = (figs["paper_title"] + " " + figs["keywords"]).str.contains(FLOW_REGEX)

    if args.all:
        selected = figs[figs["url"].str.startswith("http")].drop_duplicates(subset=["image_id"]).copy()
        out_manifest = MANIFEST_FULL
    else:
        selected = select_pilot_subset(figs, sample_size=args.sample, seed=args.seed)
        out_manifest = MANIFEST_PILOT

    IMAGES_DIR.mkdir(parents=True, exist_ok=True)
    keep_cols = [
        "image_id",
        "filename",
        "year",
        "conference",
        "paper_title",
        "keywords",
        "paper_doi",
        "encoding_types",
        "dim_types",
        "has_typology_label",
        "is_3d",
        "is_flow_candidate",
        "url",
        "thumb_url",
    ]
    records = selected[keep_cols].to_dict(orient="records")
    for idx, rec in enumerate(records):
        rec["row_idx"] = idx

    print(f"Downloading / verifying {len(records)} VIS30K figures -> {IMAGES_DIR} ...")
    ok_records: list[dict] = []
    failed = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, rec, IMAGES_DIR) for rec in records]
        for fut in tqdm(as_completed(futures), total=len(futures), desc="VIS30K images"):
            res = fut.result()
            if res is not None:
                res.pop("row_idx", None)
                ok_records.append(res)
            else:
                failed += 1

    manifest_df = pd.DataFrame(ok_records).sort_values("image_id").reset_index(drop=True)
    out_manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest_df.to_parquet(out_manifest, index=False)

    print(f"\nSaved manifest -> {out_manifest}")
    print(
        f"Downloaded/verified: {len(manifest_df):,} | Failed: {failed:,} | "
        f"3D: {int(manifest_df['is_3d'].sum()):,} | "
        f"Typology labeled: {int(manifest_df['has_typology_label'].sum()):,} | "
        f"Flow candidates: {int(manifest_df['is_flow_candidate'].sum()):,}"
    )
    print("By conference:", manifest_df["conference"].value_counts().to_dict())


if __name__ == "__main__":
    main()
