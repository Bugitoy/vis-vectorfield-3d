"""Step 2.1: Curate the real 3D vector-field figures for the Pass 2 benchmark.

Two steps:

  rank    Score every embedded VIS30K figure against text prompts describing 3D vector-field
          figures (SigLIP 2, max over prompts), take the top --top plus every figure labeled 3D
          from a flow/vector-field paper, and write contact sheets for a visual pass:
          results/figures/curation/sheet_NN.jpg and candidates.csv (gitignored: they show paper
          figures).
  export  Copy the figures chosen in configs/real_figures.yaml (optionally cropped to one panel)
          to data/real_vector_fields/<case_id>.png and rewrite curated_manifest.json.

Usage:
    uv run python -m src.data.curate_real_figures rank --tag full
    uv run python -m src.data.curate_real_figures export --tag full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModel, AutoProcessor

from src.similarity.extract_embeddings import to_tensor_features

PROMPTS = [
    "3d streamlines of a flow field",
    "3d streamtubes colored by velocity magnitude",
    "3d vector field visualized with arrow glyphs",
    "stream surface of a three-dimensional flow",
    "integral curves around a vortex in 3d",
    "pathlines in a 3d fluid simulation",
]
CURATION_DIR = Path("results/figures/curation")
REAL_DIR = Path("data/real_vector_fields")
SELECTION = Path("configs/real_figures.yaml")
CELL_W, CELL_H, CAPTION_H, COLS, ROWS = 360, 270, 44, 5, 4


def as_list(x) -> list[str]:
    return [] if x is None else [str(v) for v in list(x)]


@torch.inference_mode()
def text_features(prompts: list[str], model_id: str) -> np.ndarray:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()
    # SigLIP 2 was trained on lowercase text padded to 64 tokens.
    inputs = processor(text=[p.lower() for p in prompts], padding="max_length", max_length=64,
                       truncation=True, return_tensors="pt").to(device)
    feats = F.normalize(to_tensor_features(model.get_text_features(**inputs)).float(), dim=-1).cpu().numpy()
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return feats


def contact_sheets(cands: pd.DataFrame, out_dir: Path) -> int:
    font = ImageFont.load_default()
    per = COLS * ROWS
    n_sheets = (len(cands) + per - 1) // per
    for s in range(n_sheets):
        sheet = Image.new("RGB", (COLS * CELL_W, ROWS * (CELL_H + CAPTION_H)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, row in enumerate(cands.iloc[s * per : (s + 1) * per].itertuples()):
            x, y = (k % COLS) * CELL_W, (k // COLS) * (CELL_H + CAPTION_H)
            with Image.open(row.local_path) as im:
                im = im.convert("RGB")
                im.thumbnail((CELL_W - 8, CELL_H - 8))
                sheet.paste(im, (x + (CELL_W - im.width) // 2, y + (CELL_H - im.height) // 2))
            labels = ",".join(as_list(row.encoding_types)) or "unlabeled"
            dims = ",".join(as_list(row.dim_types)) or "?"
            mark = " *curated" if row.curated else ""
            draw.text((x + 4, y + CELL_H + 2), f"#{row.rank} {row.image_id} {row.conference} {row.year}{mark}",
                      fill="black", font=font)
            draw.text((x + 4, y + CELL_H + 16), f"{dims} | {labels} | text {row.text_score:.3f}", fill="black", font=font)
            draw.text((x + 4, y + CELL_H + 30), str(row.paper_title)[:58], fill="#555555", font=font)
        sheet.save(out_dir / f"sheet_{s + 1:02d}.jpg", quality=85)
    return n_sheets


def rank(tag: str, top: int) -> None:
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text(encoding="utf-8"))
    df = pd.read_parquet(f"data/vis30k/manifest_{tag}.parquet").reset_index(drop=True)
    ids = json.loads(Path(f"data/embeddings/{tag}_ids.json").read_text(encoding="utf-8"))
    if ids != df["image_id"].astype(str).tolist():
        raise SystemExit("manifest and embedding ids differ")
    img = np.load(f"data/embeddings/{tag}_siglip2.npy")
    txt = text_features(PROMPTS, cfg["similarity"]["models"]["siglip2"])
    scores = img @ txt.T
    df["text_score"] = scores.max(axis=1)
    df["best_prompt"] = [PROMPTS[i] for i in scores.argmax(axis=1)]
    curated = {c["image_id"] for c in json.loads((REAL_DIR / "curated_manifest.json").read_text(encoding="utf-8"))}
    df["curated"] = df["image_id"].isin(curated)

    top_idx = set(np.argsort(-df["text_score"].to_numpy())[:top])
    labeled_3d_flow = set(np.where(df["is_flow_candidate"] & df["is_3d"])[0])
    pick = sorted(top_idx | labeled_3d_flow | set(np.where(df["curated"])[0]),
                  key=lambda i: -df["text_score"].iat[i])
    cands = df.iloc[pick].copy()
    cands.insert(0, "rank", range(1, len(cands) + 1))
    cands["source"] = [("top-text" if i in top_idx else "") + (" labeled-3d-flow" if i in labeled_3d_flow else "")
                       for i in pick]

    CURATION_DIR.mkdir(parents=True, exist_ok=True)
    keep = ["rank", "image_id", "text_score", "best_prompt", "source", "curated", "year", "conference",
            "paper_title", "paper_doi", "encoding_types", "dim_types", "img_width", "img_height", "local_path"]
    out = cands[keep].copy()
    out["encoding_types"] = out["encoding_types"].map(lambda x: ";".join(as_list(x)))
    out["dim_types"] = out["dim_types"].map(lambda x: ";".join(as_list(x)))
    out.round(4).to_csv(CURATION_DIR / "candidates.csv", index=False)
    n = contact_sheets(cands, CURATION_DIR)
    print(f"{len(cands)} candidates ({len(top_idx)} top-text, {len(labeled_3d_flow)} labeled 3D flow, "
          f"{int(cands['curated'].sum())} already curated) -> {n} sheets in {CURATION_DIR}")


def write_figure(src: str, dst: Path, crop: list[float] | None) -> None:
    with Image.open(src) as im:
        im = im.convert("RGB")
        if crop:  # [left, top, right, bottom] as fractions of width/height
            l, t, r, b = crop
            im = im.crop((round(l * im.width), round(t * im.height), round(r * im.width), round(b * im.height)))
        im.save(dst)


def export(tag: str, overwrite: bool) -> None:
    sel = yaml.safe_load(SELECTION.read_text(encoding="utf-8"))["figures"]
    df = pd.read_parquet(f"data/vis30k/manifest_{tag}.parquet").set_index("image_id")
    REAL_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    kept = 0
    for fig in sel:
        row = df.loc[fig["image_id"]]
        dst = REAL_DIR / f"{fig['case_id']}.png"
        if dst.exists() and not overwrite:
            kept += 1  # already a generator input: re-saving could change its bytes
        else:
            write_figure(row["local_path"], dst, fig.get("crop"))
        manifest.append({
            "case_id": fig["case_id"], "image_id": fig["image_id"], "year": int(row["year"]),
            "conference": row["conference"], "paper_title": row["paper_title"], "paper_doi": row["paper_doi"],
            "encoding_types": as_list(row["encoding_types"]), "dim_types": as_list(row["dim_types"]),
            "encoding": fig["encoding"], "clutter": fig["clutter"], "crop": fig.get("crop"),
            "reason": fig["reason"], "file": dst.as_posix(),
        })
    (REAL_DIR / "curated_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Exported {len(manifest) - kept} figures to {REAL_DIR} ({kept} existing files kept as they are)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("rank")
    r.add_argument("--tag", default="full")
    r.add_argument("--top", type=int, default=200)
    e = sub.add_parser("export")
    e.add_argument("--tag", default="full")
    e.add_argument("--overwrite", action="store_true", help="rewrite figures that already exist")
    args = ap.parse_args()
    if args.cmd == "rank":
        rank(args.tag, args.top)
    else:
        export(args.tag, args.overwrite)


if __name__ == "__main__":
    main()
