"""Step 1.1 / 2.1: Extract L2-normalized GPU embeddings for VIS30K figures.

Supports the lean 2-model stack from configs/benchmark.yaml:
  - dinov2:  facebook/dinov2-large (pure visual structure & encoding)
  - siglip2: google/siglip2-so400m-patch16-naflex (aspect-ratio-safe semantic & text search)

Usage:
    uv run python -m src.similarity.extract_embeddings --manifest data/vis30k/manifest_pilot.parquet --tag pilot
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel, AutoProcessor


def to_tensor_features(out: object) -> torch.Tensor:
    """Safely unwrap a 2D feature tensor across transformers 4.x and 5.x outputs."""
    if isinstance(out, torch.Tensor):
        return out
    if hasattr(out, "image_embeds") and out.image_embeds is not None:
        return out.image_embeds
    if hasattr(out, "pooler_output") and out.pooler_output is not None:
        return out.pooler_output
    if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
        return out.last_hidden_state[:, 0]
    raise TypeError(f"Unexpected model output type: {type(out)}")


def load_rgb(path: str) -> Image.Image:
    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except Exception as exc:  # name the file: a bare PIL error deep in a 35k-image run says nothing
        raise RuntimeError(f"cannot read {path}: {exc}") from exc


def iter_batches(paths: list[str], batch_size: int, workers: int = 8):
    """Yield decoded image batches, decoding the next batch on worker threads while the GPU runs this one."""
    starts = range(0, len(paths), batch_size)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = None
        for start in starts:
            nxt = pool.map(load_rgb, paths[start : start + batch_size])
            if pending is not None:
                yield list(pending)
            pending = nxt
        if pending is not None:
            yield list(pending)


@torch.inference_mode()
def extract_dinov2(
    image_paths: list[str],
    model_id: str,
    batch_size: int = 32,
    device: str = "cuda",
) -> np.ndarray:
    print(f"\n[DINOv2] Loading {model_id} on {device}...")
    processor = AutoImageProcessor.from_pretrained(model_id)
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()

    chunks: list[np.ndarray] = []
    t0 = time.perf_counter()
    n_batches = (len(image_paths) + batch_size - 1) // batch_size
    for batch_imgs in tqdm(iter_batches(image_paths, batch_size), total=n_batches, desc="DINOv2 embed"):
        inputs = processor(images=batch_imgs, return_tensors="pt")
        inputs = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else None) for k, v in inputs.items()}
        outputs = model(**inputs)
        # CLS token representation
        feats = outputs.last_hidden_state[:, 0].float()
        feats = F.normalize(feats, p=2, dim=-1)
        chunks.append(feats.cpu().numpy())

    emb = np.concatenate(chunks, axis=0).astype(np.float32)
    print(f"[DINOv2] Extracted {emb.shape} in {time.perf_counter() - t0:.1f}s")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return emb


@torch.inference_mode()
def extract_siglip2(
    image_paths: list[str],
    model_id: str,
    batch_size: int = 24,
    device: str = "cuda",
) -> np.ndarray:
    print(f"\n[SigLIP 2] Loading {model_id} on {device}...")
    processor = AutoProcessor.from_pretrained(model_id)
    dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
    if device != "cuda":
        dtype = torch.float32
    model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()

    chunks: list[np.ndarray] = []
    t0 = time.perf_counter()
    n_batches = (len(image_paths) + batch_size - 1) // batch_size
    for batch_imgs in tqdm(iter_batches(image_paths, batch_size), total=n_batches, desc="SigLIP2 embed"):
        inputs = processor(images=batch_imgs, return_tensors="pt")
        inputs = {k: v.to(device=device, dtype=dtype if v.is_floating_point() else None) for k, v in inputs.items()}
        raw = model.get_image_features(**inputs)
        feats = to_tensor_features(raw).float()
        feats = F.normalize(feats, p=2, dim=-1)
        chunks.append(feats.cpu().numpy())

    emb = np.concatenate(chunks, axis=0).astype(np.float32)
    print(f"[SigLIP 2] Extracted {emb.shape} in {time.perf_counter() - t0:.1f}s")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return emb


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract DINOv2 and SigLIP 2 embeddings for VIS30K.")
    parser.add_argument("--manifest", type=Path, default=Path("data/vis30k/manifest_pilot.parquet"))
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.yaml"))
    parser.add_argument("--tag", type=str, default="pilot", help="Output filename prefix (e.g. pilot or full).")
    parser.add_argument("--models", nargs="+", default=["dinov2", "siglip2"], choices=["dinov2", "siglip2"])
    parser.add_argument("--batch-size", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_ids = cfg["similarity"]["models"]
    batch_size = args.batch_size or int(cfg["similarity"].get("batch_size", 32))
    out_dir = Path(cfg["paths"]["embeddings_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.manifest)
    image_ids = df["image_id"].astype(str).tolist()
    image_paths = df["local_path"].astype(str).tolist()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loaded {len(df):,} images from {args.manifest} | device={device}")

    ids_path = out_dir / f"{args.tag}_ids.json"
    ids_path.write_text(json.dumps(image_ids, indent=2), encoding="utf-8")

    for name in args.models:
        if name == "dinov2":
            emb = extract_dinov2(image_paths, model_ids["dinov2"], batch_size=batch_size, device=device)
        elif name == "siglip2":
            emb = extract_siglip2(
                image_paths, model_ids["siglip2"], batch_size=min(batch_size, 24), device=device
            )
        else:
            raise ValueError(f"Unsupported model: {name}")

        out_path = out_dir / f"{args.tag}_{name}.npy"
        np.save(out_path, emb)
        print(f"Saved {name} embeddings -> {out_path} ({out_path.stat().st_size / (1024**2):.1f} MB)")


if __name__ == "__main__":
    main()
