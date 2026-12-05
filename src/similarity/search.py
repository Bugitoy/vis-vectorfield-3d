"""Step 1.1 / 2.1: Cosine similarity retrieval, text-to-image search, and visual grids.

Supports:
  - Text-to-image search via SigLIP 2 (e.g., "3D vector field streamlines")
  - Image-to-image comparison across DINOv2, SigLIP 2, and hybrid blending
  - Pilot Precision@5 check on the labeled subset of the manifest

Examples:
    uv run python -m src.similarity.search --text "3D vector field streamlines flow visualization" --top-k 12 --out results/figures/pilot_text_streamlines.png
    uv run python -m src.similarity.search --query-idx 0 --out results/figures/pilot_compare_grid.png
    uv run python -m src.similarity.search --pilot-eval
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from transformers import AutoModel, AutoProcessor

from src.similarity.extract_embeddings import to_tensor_features


class SimilarityIndex:
    def __init__(
        self,
        manifest_path: Path = Path("data/vis30k/manifest_pilot.parquet"),
        embeddings_dir: Path = Path("data/embeddings"),
        tag: str = "pilot",
        config_path: Path = Path("configs/benchmark.yaml"),
    ) -> None:
        self.cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        self.df = pd.read_parquet(manifest_path).reset_index(drop=True)
        self.ids = json.loads((embeddings_dir / f"{tag}_ids.json").read_text(encoding="utf-8"))
        assert len(self.ids) == len(self.df), "Manifest and embedding ID count mismatch!"
        self.id_to_idx = {img_id: idx for idx, img_id in enumerate(self.ids)}

        self.embeddings: dict[str, np.ndarray] = {}
        for name in ("dinov2", "siglip2"):
            p = embeddings_dir / f"{tag}_{name}.npy"
            if p.exists():
                self.embeddings[name] = np.load(p)

    def search_by_index(
        self,
        query_idx: int,
        model: str = "dinov2",
        top_k: int = 5,
        alpha: float = 0.5,
        exclude_self: bool = True,
    ) -> list[tuple[int, float]]:
        if model == "hybrid":
            s_dino = self.embeddings["dinov2"] @ self.embeddings["dinov2"][query_idx]
            s_sig = self.embeddings["siglip2"] @ self.embeddings["siglip2"][query_idx]
            scores = alpha * s_dino + (1.0 - alpha) * s_sig
        else:
            emb = self.embeddings[model]
            scores = emb @ emb[query_idx]

        if exclude_self:
            scores = scores.copy()
            scores[query_idx] = -np.inf

        top_indices = np.argsort(-scores)[:top_k]
        return [(int(i), float(scores[i])) for i in top_indices]

    @torch.inference_mode()
    def search_by_text(self, query_text: str, top_k: int = 12) -> list[tuple[int, float]]:
        model_id = self.cfg["similarity"]["models"]["siglip2"]
        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.bfloat16 if device == "cuda" and torch.cuda.is_bf16_supported() else torch.float32

        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModel.from_pretrained(model_id, dtype=dtype).to(device).eval()

        # SigLIP 2 expects lowercase prompts with padding="max_length", max_length=64
        inputs = processor(
            text=[query_text.lower()],
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        ).to(device)
        raw = model.get_text_features(**inputs)
        text_feat = F.normalize(to_tensor_features(raw).float(), p=2, dim=-1).cpu().numpy()[0]

        scores = self.embeddings["siglip2"] @ text_feat
        top_indices = np.argsort(-scores)[:top_k]
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        return [(int(i), float(scores[i])) for i in top_indices]

    def format_meta(self, idx: int) -> str:
        row = self.df.iloc[idx]
        encs = list(row["encoding_types"]) if row["encoding_types"] is not None else []
        dims = list(row["dim_types"]) if row["dim_types"] is not None else []
        enc_str = ",".join(encs[:2]) if encs else "unlabeled"
        dim_str = ",".join(dims) if dims else "?"
        return f"[{idx}] {row['conference']} {row['year']} | {dim_str} | {enc_str}"

    def save_text_grid(self, query_text: str, hits: list[tuple[int, float]], out_path: Path) -> None:
        cols = 4
        rows = int(np.ceil(len(hits) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 3.6 * rows))
        axes = np.atleast_2d(axes)
        fig.suptitle(f'SigLIP 2 Text Search: "{query_text}"', fontsize=14, fontweight="bold")

        for k, ax in enumerate(axes.flat):
            ax.axis("off")
            if k >= len(hits):
                continue
            idx, score = hits[k]
            row = self.df.iloc[idx]
            with Image.open(row["local_path"]) as im:
                ax.imshow(im.convert("RGB"))
            ax.set_title(f"#{k+1} ({score:.3f})\n{self.format_meta(idx)}", fontsize=8.5)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved text retrieval grid -> {out_path}")

    def save_comparison_grid(
        self,
        query_idx: int,
        out_path: Path,
        top_k: int = 5,
        alpha: float = 0.5,
    ) -> None:
        methods = [
            ("DINOv2 (Visual Structure)", "dinov2"),
            ("SigLIP 2 (Semantics)", "siglip2"),
            (f"Hybrid (alpha={alpha:.1f})", "hybrid"),
        ]
        fig, axes = plt.subplots(len(methods), top_k + 1, figsize=(3.3 * (top_k + 1), 3.3 * len(methods)))
        q_row = self.df.iloc[query_idx]
        title_snippet = str(q_row["paper_title"])[:85]
        fig.suptitle(
            f"Query [{query_idx}] {q_row['image_id']} — {title_snippet}\n{self.format_meta(query_idx)}",
            fontsize=11,
            fontweight="bold",
        )

        with Image.open(q_row["local_path"]) as im:
            q_img = im.convert("RGB")

        for r_idx, (label, mode) in enumerate(methods):
            hits = self.search_by_index(query_idx, model=mode, top_k=top_k, alpha=alpha)
            # Column 0: Query image
            ax0 = axes[r_idx, 0]
            ax0.imshow(q_img)
            ax0.set_title(f"QUERY\n{label}", fontsize=9, fontweight="bold")
            ax0.set_xticks([])
            ax0.set_yticks([])
            for spine in ax0.spines.values():
                spine.set_edgecolor("#2563eb")
                spine.set_linewidth(2.5)

            for c_idx, (hit_idx, score) in enumerate(hits, start=1):
                ax = axes[r_idx, c_idx]
                ax.axis("off")
                with Image.open(self.df.iloc[hit_idx]["local_path"]) as im:
                    ax.imshow(im.convert("RGB"))
                ax.set_title(f"#{c_idx} cos={score:.3f}\n{self.format_meta(hit_idx)}", fontsize=8)

        plt.tight_layout(rect=[0, 0, 1, 0.93])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved DINOv2 vs SigLIP 2 comparison grid -> {out_path}")

    def run_pilot_eval(self, top_k: int = 5) -> dict:
        """Compute quick Precision@k on the typology-labeled subset of the pilot manifest."""
        labeled_mask = self.df["has_typology_label"].to_numpy()
        labeled_indices = np.where(labeled_mask)[0]
        enc_sets = [set(x) if x is not None else set() for x in self.df["encoding_types"]]
        is_3d = self.df["is_3d"].to_numpy()
        has_dim = self.df["dim_types"].apply(lambda x: x is not None and len(x) > 0).to_numpy()

        results = {}
        for mode in ("dinov2", "siglip2", "hybrid"):
            if mode == "hybrid":
                sim = (
                    0.5 * (self.embeddings["dinov2"] @ self.embeddings["dinov2"].T)
                    + 0.5 * (self.embeddings["siglip2"] @ self.embeddings["siglip2"].T)
                )
            else:
                e = self.embeddings[mode]
                sim = e @ e.T

            # Restrict candidate pool to labeled figures so Precision@k is well-defined
            sub_sim = sim[np.ix_(labeled_indices, labeled_indices)]
            np.fill_diagonal(sub_sim, -np.inf)
            top_neighbors = np.argsort(-sub_sim, axis=1)[:, :top_k]

            enc_p_at_k = []
            dim_p_at_k = []
            for local_q, nbrs in enumerate(top_neighbors):
                q_global = labeled_indices[local_q]
                q_enc = enc_sets[q_global]
                nbr_globals = labeled_indices[nbrs]
                enc_hits = [1.0 if len(q_enc & enc_sets[n]) > 0 else 0.0 for n in nbr_globals]
                enc_p_at_k.append(float(np.mean(enc_hits)))
                if has_dim[q_global]:
                    valid_dim_nbrs = [n for n in nbr_globals if has_dim[n]]
                    if valid_dim_nbrs:
                        dim_hits = [1.0 if is_3d[q_global] == is_3d[n] else 0.0 for n in valid_dim_nbrs]
                        dim_p_at_k.append(float(np.mean(dim_hits)))

            results[mode] = {
                f"encoding_P@{top_k}": round(float(np.mean(enc_p_at_k)), 4),
                f"dim_2d3d_P@{top_k}": round(float(np.mean(dim_p_at_k)), 4),
                "n_labeled_queries": int(len(labeled_indices)),
            }

        print(f"\n=== Pilot Typology Retrieval Check (n={len(labeled_indices)} labeled figures) ===")
        for mode, metrics in results.items():
            print(f"  {mode:8s} -> {metrics}")
        return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Search VIS30K embeddings.")
    parser.add_argument("--manifest", type=Path, default=Path("data/vis30k/manifest_pilot.parquet"))
    parser.add_argument("--tag", type=str, default="pilot")
    parser.add_argument("--text", type=str, default=None, help="Run SigLIP 2 text-to-image query.")
    parser.add_argument("--query-idx", type=int, default=None, help="Manifest row index for image query.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--pilot-eval", action="store_true")
    args = parser.parse_args()

    idx = SimilarityIndex(manifest_path=args.manifest, tag=args.tag)

    if args.pilot_eval:
        idx.run_pilot_eval(top_k=args.top_k)

    if args.text:
        hits = idx.search_by_text(args.text, top_k=args.top_k)
        print(f'\nTop-{len(hits)} SigLIP 2 text hits for "{args.text}":')
        for rank, (i, score) in enumerate(hits, 1):
            row = idx.df.iloc[i]
            print(f"  {rank:2d}. [{i:4d}] cos={score:.3f} | {idx.format_meta(i)} | {row['paper_title'][:70]}")
        if args.out:
            idx.save_text_grid(args.text, hits, args.out)

    if args.query_idx is not None:
        out = args.out or Path(f"results/figures/pilot_compare_q{args.query_idx}.png")
        idx.save_comparison_grid(args.query_idx, out, top_k=args.top_k, alpha=args.alpha)


if __name__ == "__main__":
    main()
