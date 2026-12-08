"""Step 1.3b: Does a reconstruction match the GT or its depth mirror?

A single front view cannot tell an object from its mirror image in depth (z -> -z): both project
to the same silhouette, and only occlusion and shading disagree. The same mirror appears when a
multi-view API reads 'left' and 'right' the other way round from how the views were rendered.
This aligns a reconstruction to gt.glb and to the depth-mirrored gt.glb with the same synthetic
aligner and compares the best dilated voxel IoU.

Usage:
    uv run python -m src.eval.mirror_check --case syn_swirl_vortex \
        normal=data/ablations/multiview/hunyuan3d_2mv swapped=data/ablations/multiview/hunyuan3d_2mv_swapped
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import trimesh
import yaml
from PIL import Image

from src.eval.multiview_render import GLBSceneRenderer, align_synthetic_mesh
from src.reconstruct.pilot_cases import PILOT_FIVE


def depth_mirror(gt_glb: Path, out_glb: Path) -> None:
    mesh = trimesh.load(gt_glb, force="mesh")
    mirrored = mesh.copy()
    mirrored.apply_transform(np.diag([1.0, 1.0, -1.0, 1.0]))  # trimesh flips the winding for det < 0
    mirrored.export(out_glb)


def best_fit(recon_glb: Path, gt_glb: Path, cfg: dict) -> dict:
    views = cfg["benchmark"]["canonical_views"]
    a = tuple(cfg["benchmark"]["align_render_size"])
    gt_lo = GLBSceneRenderer(gt_glb, size=a).render_canonical_views(views, rot_3x3=np.eye(3), size=a)
    _, info = align_synthetic_mesh(
        recon_glb,
        gt_glb,
        views,
        gt_lo,
        voxel_res=int(cfg["evaluation"]["voxel_align_resolution"]),
        dilation_cells=int(cfg["evaluation"]["voxel_align_dilation_cells"]),
        tie_tol=float(cfg["evaluation"]["synthetic_alignment_tie_tolerance"]),
        fine_sweep=list(cfg["evaluation"]["fine_sweep_degrees"]),
        align_size=a,
    )
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Compare a reconstruction's fit to the GT vs. its depth mirror.")
    ap.add_argument("--case", required=True, help="Synthetic case_id.")
    ap.add_argument("runs", nargs="+", help="LABEL=DIR pairs, each DIR holding <case_id>.glb")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text(encoding="utf-8"))
    case = {c.case_id: c for c in PILOT_FIVE}[args.case]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        mirror_glb = Path(d) / "gt_depth_mirror.glb"
        depth_mirror(case.gt_glb, mirror_glb)
        for spec in args.runs:
            label, _, run_dir = spec.partition("=")
            glb = Path(run_dir) / f"{case.case_id}.glb"
            gt = best_fit(glb, case.gt_glb, cfg)
            mi = best_fit(glb, mirror_glb, cfg)
            verdict = "GT" if gt["best_dilated_voxel_iou"] > mi["best_dilated_voxel_iou"] else "MIRROR"
            print(
                f"{label:12s} voxIoU vs GT {gt['best_dilated_voxel_iou']:.3f} (front {gt['front_score']:.3f}) | "
                f"vs depth-mirror {mi['best_dilated_voxel_iou']:.3f} (front {mi['front_score']:.3f}) -> fits {verdict}"
            )


if __name__ == "__main__":
    main()
