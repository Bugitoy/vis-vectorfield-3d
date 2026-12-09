"""Step 1.3 / 2.2: Full 3D reconstruction evaluation pipeline.

Includes:
  - Analytical sphere voxel-fill calibration check (`verify_voxel_fill_accuracy`)
  - Genuine rotated-GT end-to-end pipeline self-test (rotates gt.glb sideways + upside-down,
    runs full alignment -> render -> blob/thickness metrics -> DINOv2/SigLIP2 scoring, verifying ~1.0x)
  - Primary flattening metric: rotation-invariant `thickness_vs_gt` (principal-axis box)
  - Second and third self-tests with off-grid 30 deg yaw and in-plane roll scrambles
    (exercise the x/y/z fine sweep)
  - Area-weighted fragmentation (`n_major_components_1pct`) + component-colored sheets
    (results/figures/components_<case>.png) so broken streamtubes are visible
  - Headline bloat for tube bundles: `relative_bloat_surface`
  - DINOv2-assisted real-figure orientation alignment, plus optional manual poses for flagged
    cases (real or synthetic) in configs/alignment_overrides.json, with the automatic pick's
    distance to the override logged as `auto_vs_override_deg`

Usage:
    uv run python -m src.eval.evaluate_3d                         # Pass 1 pilot -> results/3d_eval_metrics.csv
    uv run python -m src.eval.evaluate_3d --set full              # Pass 2 benchmark -> results/3d_eval_full.csv
    uv run python -m src.eval.evaluate_3d --set full --cases ID   # re-score one case, keep the other rows

Cases with no reconstruction from any model are skipped. A --cases or --runs run replaces only
its own (case, model) rows in the output CSV and its own entries in the GT calibration JSON, so a
new generator can be scored on its own and merged into the table:
    uv run python -m src.eval.evaluate_3d --set full --runs mymodel=data/reconstructions/mymodel
(its case sheets are then written as multiview_<case>_<label>.png, next to the full sheets).
"""

from __future__ import annotations

import argparse

import gc
import json
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import trimesh
import yaml
from PIL import Image, ImageOps
from scipy.spatial.transform import Rotation
from transformers import AutoImageProcessor, AutoModel, AutoProcessor

from src.eval.blob_metrics import (
    apply_rotation_3x3,
    compute_structural_metrics,
    normalize_mesh_unit_sphere,
    verify_voxel_fill_accuracy,
    weld_by_position,
)
from src.eval.multiview_render import (
    GLBSceneRenderer,
    align_real_figure_mesh,
    align_synthetic_mesh,
)
from src.reconstruct.pilot_cases import PILOT_FIVE, PilotCase, benchmark_cases
from src.similarity.extract_embeddings import to_tensor_features


class VisionScorer:
    """Computes L2-normalized DINOv2 and SigLIP 2 embeddings for rendered views on GPU."""

    def __init__(self, cfg: dict) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dino_id = cfg["similarity"]["models"]["dinov2"]
        self.siglip_id = cfg["similarity"]["models"]["siglip2"]

        self.dino_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.dino_proc = AutoImageProcessor.from_pretrained(self.dino_id)
        self.dino_model = AutoModel.from_pretrained(self.dino_id, dtype=self.dino_dtype).to(self.device).eval()

        self.sig_dtype = (
            torch.bfloat16
            if self.device == "cuda" and torch.cuda.is_bf16_supported()
            else (torch.float16 if self.device == "cuda" else torch.float32)
        )
        self.sig_proc = AutoProcessor.from_pretrained(self.siglip_id)
        self.sig_model = AutoModel.from_pretrained(self.siglip_id, dtype=self.sig_dtype).to(self.device).eval()

    @torch.inference_mode()
    def embed_dinov2(self, images: list[Image.Image]) -> np.ndarray:
        rgb = [im.convert("RGB") for im in images]
        d_in = self.dino_proc(images=rgb, return_tensors="pt")
        d_in = {
            k: v.to(device=self.device, dtype=self.dino_dtype if v.is_floating_point() else None)
            for k, v in d_in.items()
        }
        return F.normalize(self.dino_model(**d_in).last_hidden_state[:, 0].float(), p=2, dim=-1).cpu().numpy()

    @torch.inference_mode()
    def embed_dinov2_patches(self, images: list[Image.Image]) -> np.ndarray:
        """Per-patch L2-normalized DINOv2 tokens, shape (N, n_patches, D).

        Unlike the CLS token, patch tokens keep their spatial position, so comparing them
        location-by-location distinguishes an image from its left-right mirror.
        """
        rgb = [im.convert("RGB") for im in images]
        d_in = self.dino_proc(images=rgb, return_tensors="pt")
        d_in = {
            k: v.to(device=self.device, dtype=self.dino_dtype if v.is_floating_point() else None)
            for k, v in d_in.items()
        }
        n_reg = int(getattr(self.dino_model.config, "num_register_tokens", 0) or 0)
        tokens = self.dino_model(**d_in).last_hidden_state[:, 1 + n_reg :].float()
        return F.normalize(tokens, p=2, dim=-1).cpu().numpy()

    @torch.inference_mode()
    def embed_images(self, images: list[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        rgb = [im.convert("RGB") for im in images]
        d_feat = self.embed_dinov2(rgb)

        s_in = self.sig_proc(images=rgb, return_tensors="pt")
        s_in = {
            k: v.to(device=self.device, dtype=self.sig_dtype if v.is_floating_point() else None)
            for k, v in s_in.items()
        }
        s_raw = self.sig_model.get_image_features(**s_in)
        s_feat = F.normalize(to_tensor_features(s_raw).float(), p=2, dim=-1).cpu().numpy()
        return d_feat, s_feat


def load_alignment_overrides(path: Path = Path("configs/alignment_overrides.json")) -> dict[str, np.ndarray]:
    """Load optional per-mesh manual poses keyed '<model>/<case_id>': Euler XYZ degrees or a 3x3 matrix.
    Non-list entries (e.g. "_reasons") are documentation and are skipped."""
    if not path.exists():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    out: dict[str, np.ndarray] = {}
    for key, spec in raw.items():
        if isinstance(spec, list) and len(spec) == 3 and isinstance(spec[0], (int, float)):
            out[key] = Rotation.from_euler("xyz", spec, degrees=True).as_matrix()
        elif isinstance(spec, list) and len(spec) == 3 and isinstance(spec[0], list):
            out[key] = np.asarray(spec, dtype=np.float64)
    return out


def run_rotated_gt_self_test(
    gt_glb: Path,
    gt_mesh: trimesh.Trimesh,
    gt_views_lo: dict[str, Image.Image],
    gt_d: np.ndarray,
    gt_s: np.ndarray,
    views: list[dict],
    view_names: list[str],
    scorer: VisionScorer,
    vox_align_res: int,
    vox_dil: int,
    tie_tol: float,
    vox_metric_res: int,
    fine_sweep: list[float],
    eval_size: tuple[int, int],
    align_size: tuple[int, int],
    rot_scramble: np.ndarray | None = None,
    prefix: str = "rotated_selftest",
    raise_on_fail: bool = True,
) -> dict:
    """Genuine end-to-end self-test: rotate gt.glb by a known scramble and verify recovery == 1.0x.

    Default scramble is the cube rotation Rx(90) @ Rz(90). Passing a scramble of the form
    cube_rotation @ R_axis(deg) exercises the fine sweep (the recovery must be R_axis(-deg) @ cube^T).
    """
    if rot_scramble is None:
        rot_scramble = Rotation.from_euler("xz", [90.0, 90.0], degrees=True).as_matrix()
    scrambled = apply_rotation_3x3(trimesh.load(gt_glb, force="mesh"), rot_scramble)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp_glb = Path(tmpdir) / "scrambled_gt.glb"
        scrambled.export(tmp_glb)

        recovered_rot, align_info = align_synthetic_mesh(
            recon_glb=tmp_glb,
            gt_glb=gt_glb,
            views=views,
            gt_views_lowres=gt_views_lo,
            voxel_res=vox_align_res,
            dilation_cells=vox_dil,
            tie_tol=tie_tol,
            fine_sweep=fine_sweep,
            align_size=align_size,
        )
        renderer = GLBSceneRenderer(tmp_glb, size=eval_size)
        rec_views = renderer.render_canonical_views(views, rot_3x3=recovered_rot, size=eval_size)
        del renderer
        gc.collect()

        rec_mesh_aligned = apply_rotation_3x3(normalize_mesh_unit_sphere(trimesh.load(tmp_glb, force="mesh")), recovered_rot)
        struct = compute_structural_metrics(rec_mesh_aligned, gt_mesh=gt_mesh, voxel_res=vox_metric_res)

        rec_d, rec_s = scorer.embed_images([rec_views[vn] for vn in view_names])
        d_sims = np.sum(rec_d * gt_d, axis=1)
        s_sims = np.sum(rec_s * gt_s, axis=1)

        # Residual rotation error (degrees) between recovered_rot @ rot_scramble and identity
        net_rot = recovered_rot @ rot_scramble
        rot_err_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(net_rot) - 1.0) * 0.5, -1.0, 1.0))))

    p = prefix
    result = {
        f"{p}_rot_err_deg": round(rot_err_deg, 2),
        f"{p}_vox_iou": align_info["best_dilated_voxel_iou"],
        f"{p}_bloat_filled": struct["relative_bloat_filled"],
        f"{p}_thickness_vs_gt": struct["thickness_vs_gt"],
        f"{p}_comp_ratio": struct["component_ratio_vs_gt"],
        f"{p}_dino_front": round(float(d_sims[0]), 4),
        f"{p}_dino_novel": round(float(np.mean(d_sims[1:])), 4),
        f"{p}_siglip_front": round(float(s_sims[0]), 4),
        f"{p}_passed": bool(
            rot_err_deg < 5.0
            and abs(struct["relative_bloat_filled"] - 1.0) <= 0.05
            and abs(struct["thickness_vs_gt"] - 1.0) <= 0.03
            and float(d_sims[0]) >= 0.98
            and float(np.mean(d_sims[1:])) >= 0.98
        ),
    }
    if not result[f"{p}_passed"]:
        msg = f"{p} end-to-end self-test FAILED for {gt_glb}: {result}"
        if raise_on_fail:
            raise RuntimeError(msg)
        print(f"  WARNING: {msg}")
    return result


def render_component_colored_views(
    glb_path: Path,
    rot_3x3: np.ndarray,
    views: list[dict],
    size: tuple[int, int],
) -> dict[str, Image.Image]:
    """Render a mesh with every connected piece in its own color (pieces >= 0.1% of area vivid,
    smaller specks gray).

    Makes fragmentation visible: a streamtube broken into 3 segments shows up as 3 colors. The
    threshold is 0.1%, not 1%: with ~14 tubes each holding ~7% of the area, a tube chopped into
    10 segments yields ~0.7% pieces, which a 1% threshold would wrongly gray out as 'minor'.
    Normalization matches GLBSceneRenderer exactly because the geometry (and so its bounds)
    is unchanged, only re-colored.
    """
    mesh = weld_by_position(trimesh.load(glb_path, force="mesh"))  # UV seams must not split pieces
    n_faces = len(mesh.faces)
    labels = trimesh.graph.connected_component_labels(mesh.face_adjacency, node_count=n_faces)
    area = np.bincount(labels, weights=mesh.area_faces)
    frac = area / max(float(area.sum()), 1e-12)

    # Largest pieces get the most distinct colors; sub-0.1% specks are neutral gray
    order = np.argsort(-area)
    palette = (plt.get_cmap("tab20")(np.arange(20))[:, :3] * 255).astype(np.uint8)
    label_rgb = np.full((len(area), 3), 150, dtype=np.uint8)
    for rank, lab in enumerate(order):
        if frac[lab] >= 0.001:
            label_rgb[lab] = palette[rank % len(palette)]
    face_rgba = np.concatenate([label_rgb[labels], np.full((n_faces, 1), 255, dtype=np.uint8)], axis=1)

    # Unmerge so each face owns its vertices -> exact per-face colors in the glTF COLOR_0 channel
    flat = trimesh.Trimesh(
        vertices=mesh.vertices[mesh.faces].reshape(-1, 3),
        faces=np.arange(n_faces * 3, dtype=np.int64).reshape(-1, 3),
        vertex_colors=np.repeat(face_rgba, 3, axis=0),
        process=False,
    )
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmpdir:
        tmp_glb = Path(tmpdir) / "components.glb"
        flat.export(tmp_glb)
        renderer = GLBSceneRenderer(tmp_glb, size=size)
        out = renderer.render_canonical_views(views, rot_3x3=rot_3x3, size=size)
        del renderer
        gc.collect()
    return out


def save_multiview_sheet(
    case: PilotCase,
    views: list[dict],
    rows_data: list[tuple[str, dict[str, Image.Image], str]],
    out_path: Path,
) -> None:
    """Save a crisp side-by-side multi-view comparison sheet across GT / models."""
    n_rows = len(rows_data)
    n_cols = len(views)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(3.1 * n_cols, 3.3 * n_rows))
    axes = np.atleast_2d(axes)

    fig.suptitle(f"{case.case_id} — {case.description}", fontsize=13, fontweight="bold")
    for r, (row_title, img_map, subtitle) in enumerate(rows_data):
        for c, v in enumerate(views):
            ax = axes[r, c]
            vname = v["name"]
            if vname in img_map and img_map[vname] is not None:
                ax.imshow(img_map[vname])
            else:
                ax.set_facecolor("#f3f4f6")
                ax.text(
                    0.5,
                    0.5,
                    "No GT novel view\n(real paper figure)",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="#6b7280",
                )
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f"{vname}\n(az={v['azimuth']:.0f}°, el={v['elevation']:.0f}°)", fontsize=9, fontweight="bold")
            if c == 0:
                ax.set_ylabel(f"{row_title}\n{subtitle}", fontsize=8.2, fontweight="bold")

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"  Saved multi-view sheet -> {out_path}")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Step 1.3 evaluation of reconstructed meshes (baseline or a variant).")
    ap.add_argument(
        "--runs",
        nargs="+",
        default=None,
        help="LABEL=DIR pairs, each DIR holding <case_id>.glb (default: every config model under "
        "paths.reconstructions_dir). LABEL names the row and the override key '<LABEL>/<case_id>'.",
    )
    ap.add_argument(
        "--set",
        choices=["pilot", "full"],
        default="pilot",
        help="pilot = the 5 Pass 1 cases -> 3d_eval_metrics.csv; full = the Pass 2 benchmark (17 synthetic + "
        "20 real) -> 3d_eval_full.csv (default: %(default)s).",
    )
    ap.add_argument(
        "--cases", type=str, default=None, help="Only these case_ids of --set (comma-separated); other rows are kept."
    )
    ap.add_argument("--input-dir", type=Path, default=None, help="Real figures: align to <dir>/<case_id>.png (e.g. cleaned).")
    ap.add_argument("--tag", type=str, default=None, help="Write results/ablations/3d_eval_<tag>.csv and figures/ablations/<tag>/.")
    ap.add_argument("--skip-selftests", action="store_true", help="Skip the rotated-GT self-tests (aligner unchanged).")
    return ap.parse_args()


def main() -> None:
    args = _parse_args()
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text(encoding="utf-8"))
    views = cfg["benchmark"]["canonical_views"]
    view_names = [v["name"] for v in views]
    eval_size = (512, 512)
    align_size = tuple(cfg["benchmark"]["align_render_size"])
    vox_align_res = int(cfg["evaluation"]["voxel_align_resolution"])
    vox_dil = int(cfg["evaluation"]["voxel_align_dilation_cells"])
    tie_tol = float(cfg["evaluation"]["alignment_tie_tolerance"])
    syn_tie_tol = float(cfg["evaluation"]["synthetic_alignment_tie_tolerance"])
    vox_metric_res = int(cfg["evaluation"]["voxel_metric_resolution"])
    fine_sweep = list(cfg["evaluation"]["fine_sweep_degrees"])
    recon_root = Path(cfg["paths"]["reconstructions_dir"])
    if args.runs:
        runs = {}
        for spec in args.runs:
            label, _, d = spec.partition("=")
            if not d:
                raise SystemExit(f"--runs expects LABEL=DIR, got {spec!r}")
            runs[label] = Path(d)
    else:
        runs = {m: recon_root / m for m in cfg["evaluation"]["models"]}
    models = list(runs)
    figures_dir = Path(cfg["paths"]["figures_dir"])
    results_dir = Path(cfg["paths"]["results_dir"])
    if args.tag:
        figures_dir = figures_dir / "ablations" / args.tag
        results_dir = results_dir / "ablations"
    results_dir.mkdir(parents=True, exist_ok=True)
    wanted = None if args.cases is None else {c.strip() for c in args.cases.split(",") if c.strip()}
    pool = PILOT_FIVE if args.set == "pilot" else benchmark_cases()
    cases = [c for c in pool if wanted is None or c.case_id in wanted]
    if wanted is not None and len(cases) != len(wanted):
        hint = " (not a pilot case: add --set full)" if args.set == "pilot" else ""
        raise SystemExit(f"Unknown case_id(s): {sorted(wanted - {c.case_id for c in pool})}{hint}")
    unscored = [c.case_id for c in cases if not any((d / f"{c.case_id}.glb").exists() for d in runs.values())]
    if unscored:
        print(f"No reconstruction yet, skipping {len(unscored)} case(s): {', '.join(unscored)}")
    cases = [c for c in cases if c.case_id not in unscored]
    case_order = {c.case_id: i for i, c in enumerate(pool)}
    # Runs over a subset of cases or models merge into the existing table instead of replacing it
    partial = args.cases is not None or args.runs is not None
    # A model scored on its own must not overwrite the all-model case sheets
    sheet_suffix = "_" + "_".join(models) if args.runs and not args.tag else ""

    # 0. Verify closed-shape voxel fill matches true analytical volume
    sphere_check = verify_voxel_fill_accuracy(voxel_res=vox_metric_res)
    print(
        f"[Voxel Calibration Check OK] Unit sphere true={sphere_check['sphere_true_vol_frac']:.4f}, "
        f"measured={sphere_check['sphere_measured_voxel_fill']:.4f} "
        f"(rel_err={sphere_check['sphere_rel_error']:.1%})"
    )

    overrides = load_alignment_overrides()
    comp_views = [v for v in views if v["name"] in ("front_0", "side_90", "top")]
    scorer = VisionScorer(cfg)

    gt_calibration: list[dict] = []
    metric_rows: list[dict] = []

    for case in cases:
        print(f"\n=== Evaluating {case.case_id} ({case.kind}) ===")
        case_input = case.input_png
        if args.input_dir is not None and (args.input_dir / f"{case.case_id}.png").exists():
            case_input = args.input_dir / f"{case.case_id}.png"
        sheet_rows: list[tuple[str, dict[str, Image.Image], str]] = []
        component_rows: list[tuple[str, dict[str, Image.Image], str]] = []

        if case.kind == "synthetic" and case.gt_glb is not None:
            gt_renderer = GLBSceneRenderer(case.gt_glb, size=eval_size)
            gt_views_hi = gt_renderer.render_canonical_views(views, rot_3x3=np.eye(3), size=eval_size)
            gt_views_lo = {k: im.resize(align_size, Image.Resampling.BILINEAR) for k, im in gt_views_hi.items()}
            gt_mesh = normalize_mesh_unit_sphere(trimesh.load(case.gt_glb, force="mesh"))

            gt_struct = compute_structural_metrics(gt_mesh, gt_mesh=gt_mesh, voxel_res=vox_metric_res)
            gt_d, gt_s = scorer.embed_images([gt_views_hi[vn] for vn in view_names])

            if not args.skip_selftests:
                # Genuine rotated-GT end-to-end self-test
                selftest = run_rotated_gt_self_test(
                    gt_glb=case.gt_glb,
                    gt_mesh=gt_mesh,
                    gt_views_lo=gt_views_lo,
                    gt_d=gt_d,
                    gt_s=gt_s,
                    views=views,
                    view_names=view_names,
                    scorer=scorer,
                    vox_align_res=vox_align_res,
                    vox_dil=vox_dil,
                    tie_tol=syn_tie_tol,
                    vox_metric_res=vox_metric_res,
                    fine_sweep=fine_sweep,
                    eval_size=eval_size,
                    align_size=align_size,
                )
                # Second self-test with an off-grid 30 deg yaw to exercise the fine yaw sweep
                yaw_scramble = (
                    Rotation.from_euler("xz", [90.0, 90.0], degrees=True).as_matrix()
                    @ Rotation.from_euler("y", 30.0, degrees=True).as_matrix()
                )
                selftest_yaw = run_rotated_gt_self_test(
                    gt_glb=case.gt_glb,
                    gt_mesh=gt_mesh,
                    gt_views_lo=gt_views_lo,
                    gt_d=gt_d,
                    gt_s=gt_s,
                    views=views,
                    view_names=view_names,
                    scorer=scorer,
                    vox_align_res=vox_align_res,
                    vox_dil=vox_dil,
                    tie_tol=syn_tie_tol,
                    vox_metric_res=vox_metric_res,
                    fine_sweep=fine_sweep,
                    eval_size=eval_size,
                    align_size=align_size,
                    rot_scramble=yaw_scramble,
                    prefix="yaw30_selftest",
                    raise_on_fail=True,
                )

                # Third self-test with an off-grid 30 deg in-plane roll (exercises the z sweep that
                # generators which lay flat figures on the ground need after the pitch-up)
                roll_scramble = (
                    Rotation.from_euler("xz", [90.0, 90.0], degrees=True).as_matrix()
                    @ Rotation.from_euler("z", 30.0, degrees=True).as_matrix()
                )
                selftest_roll = run_rotated_gt_self_test(
                    gt_glb=case.gt_glb,
                    gt_mesh=gt_mesh,
                    gt_views_lo=gt_views_lo,
                    gt_d=gt_d,
                    gt_s=gt_s,
                    views=views,
                    view_names=view_names,
                    scorer=scorer,
                    vox_align_res=vox_align_res,
                    vox_dil=vox_dil,
                    tie_tol=syn_tie_tol,
                    vox_metric_res=vox_metric_res,
                    fine_sweep=fine_sweep,
                    eval_size=eval_size,
                    align_size=align_size,
                    rot_scramble=roll_scramble,
                    prefix="roll30_selftest",
                    raise_on_fail=True,
                )
            if args.skip_selftests:
                selftest = selftest_yaw = selftest_roll = {}
            gt_cal_entry = {
                "case_id": case.case_id,
                **sphere_check,
                **selftest,
                **selftest_yaw,
                **selftest_roll,
                **gt_struct,
            }
            gt_calibration.append(gt_cal_entry)
            st_msg = (
                "self-tests skipped"
                if args.skip_selftests
                else (
                    f"rotated_selftest=PASS (rot_err={selftest['rotated_selftest_rot_err_deg']} deg, "
                    f"dino={selftest['rotated_selftest_dino_front']:.3f}/{selftest['rotated_selftest_dino_novel']:.3f}, "
                    f"bloat={selftest['rotated_selftest_bloat_filled']:.2f}x) | "
                    f"yaw30_selftest={'PASS' if selftest_yaw['yaw30_selftest_passed'] else 'FAIL'} "
                    f"(rot_err={selftest_yaw['yaw30_selftest_rot_err_deg']} deg) | "
                    f"roll30_selftest={'PASS' if selftest_roll['roll30_selftest_passed'] else 'FAIL'} "
                    f"(rot_err={selftest_roll['roll30_selftest_rot_err_deg']} deg)"
                )
            )
            print(
                f"  [GT calibration] vox_filled={gt_struct[f'voxel_filled_fill_{vox_metric_res}']:.4f}, "
                f"hull_fill={gt_struct['gt_convex_hull_filled_fill']:.4f} "
                f"(true={gt_struct['gt_convex_hull_true_vol_frac']:.4f}), "
                f"comps={gt_struct['n_components']}, thick={gt_struct['thickness_ratio']:.3f} | {st_msg}"
            )
            sheet_rows.append(
                (
                    "VTK Ground Truth",
                    gt_views_hi,
                    f"vox={gt_struct[f'voxel_surface_fill_{vox_metric_res}']:.3f} | pieces={gt_struct['n_components_0p1pct']} "
                    f"| thick={gt_struct['thickness_ratio']:.2f}",
                )
            )
            component_rows: list[tuple[str, dict[str, Image.Image], str]] = [
                (
                    "VTK Ground Truth",
                    render_component_colored_views(case.gt_glb, np.eye(3), comp_views, eval_size),
                    f"{gt_struct['n_components_0p1pct']} pieces >=0.1% area\n({gt_struct['n_components']} total)",
                )
            ]
        else:
            gt_mesh = None
            gt_views_hi = {}
            gt_views_lo = {}
            with Image.open(case_input) as im:
                raw_real = im.convert("RGB")
                arr_r = np.asarray(raw_real, dtype=np.int16)
                h0, w0, _ = arr_r.shape
                corners = np.array([arr_r[0, 0], arr_r[0, w0 - 1], arr_r[h0 - 1, 0], arr_r[h0 - 1, w0 - 1]])
                bg_rgb = tuple(int(c) for c in np.median(corners, axis=0))
                real_input_sq = ImageOps.pad(raw_real, eval_size, method=Image.Resampling.BILINEAR, color=bg_rgb)
            real_d, real_s = scorer.embed_images([real_input_sq])
            input_label = "Cleaned Input PNG" if case_input != case.input_png else "Paper Input PNG"
            sheet_rows.append((input_label, {"front_0": real_input_sq}, "real VIS30K figure"))

        for model_name in models:
            recon_glb = runs[model_name] / f"{case.case_id}.glb"
            if not recon_glb.exists():
                print(f"  [{model_name:8s}] MISSING -> skipping ({recon_glb})")
                continue

            if case.kind == "synthetic" and case.gt_glb is not None:
                best_rot, align_info = align_synthetic_mesh(
                    recon_glb=recon_glb,
                    gt_glb=case.gt_glb,
                    views=views,
                    gt_views_lowres=gt_views_lo,
                    voxel_res=vox_align_res,
                    dilation_cells=vox_dil,
                    tie_tol=syn_tie_tol,
                    fine_sweep=fine_sweep,
                    align_size=align_size,
                    override_rot=overrides.get(f"{model_name}/{case.case_id}"),
                )
            else:
                ov_key = f"{model_name}/{case.case_id}"
                best_rot, align_info = align_real_figure_mesh(
                    recon_glb=recon_glb,
                    input_png=case_input,
                    dino_embed_fn=scorer.embed_dinov2,
                    dino_patch_fn=scorer.embed_dinov2_patches,
                    override_rot=overrides.get(ov_key),
                    tie_tol=tie_tol,
                    fine_sweep=fine_sweep,
                    align_size=align_size,
                )

            rec_renderer = GLBSceneRenderer(recon_glb, size=eval_size)
            rec_views_hi = rec_renderer.render_canonical_views(views, rot_3x3=best_rot, size=eval_size)

            rec_mesh_raw = normalize_mesh_unit_sphere(trimesh.load(recon_glb, force="mesh"))
            rec_mesh_aligned = apply_rotation_3x3(rec_mesh_raw, best_rot)
            struct = compute_structural_metrics(rec_mesh_aligned, gt_mesh=gt_mesh, voxel_res=vox_metric_res)

            rec_d, rec_s = scorer.embed_images([rec_views_hi[vn] for vn in view_names])
            row: dict = {
                "case_id": case.case_id,
                "kind": case.kind,
                "model": model_name,
                "recon_glb": recon_glb.as_posix(),
                "input_png": case_input.as_posix(),
                **align_info,
                **struct,
            }

            if case.kind == "synthetic":
                d_sims = np.sum(rec_d * gt_d, axis=1)
                s_sims = np.sum(rec_s * gt_s, axis=1)
                d_front = float(d_sims[0])
                d_novel = float(np.mean(d_sims[1:]))
                s_front = float(s_sims[0])
                s_novel = float(np.mean(s_sims[1:]))
                row.update(
                    {
                        "dinov2_front_0": round(d_front, 4),
                        "dinov2_novel_mean": round(d_novel, 4),
                        "dinov2_front_to_novel_drop": round(d_front - d_novel, 4),
                        "siglip2_front_0": round(s_front, 4),
                        "siglip2_novel_mean": round(s_novel, 4),
                        "siglip2_front_to_novel_drop": round(s_front - s_novel, 4),
                        **{f"dinov2_{vn}": round(float(x), 4) for vn, x in zip(view_names, d_sims)},
                        **{f"siglip2_{vn}": round(float(x), 4) for vn, x in zip(view_names, s_sims)},
                    }
                )
                sub = (
                    f"bloat={struct['relative_bloat_surface']:.2f}x | thick={struct['thickness_vs_gt']:.2f}x | "
                    f"pieces={struct['n_components_0p1pct']}\n"
                    f"DINO {d_front:.2f}->{d_novel:.2f} (drop {d_front - d_novel:+.2f})"
                )
                print(
                    f"  [{model_name:8s}] align={align_info['alignment_mode']} "
                    f"(front={align_info['front_score']:.3f} [cov {align_info['front_coverage_iou']:.3f}, "
                    f"rgb {align_info['front_coarse_rgb_corr']:.3f}], ties={align_info['n_ties']}, "
                    f"voxIoU={align_info['best_dilated_voxel_iou']:.3f}, "
                    f"front gap={align_info['auto_front_gap']:.3f}"
                    f"{' AMBIGUOUS-check manually' if align_info['pose_ambiguous_check_manually'] else ''}, "
                    f"auto_vs_override={align_info['auto_vs_override_deg']} deg, "
                    f"rot_xyz=[{align_info['align_rot_euler_xyz_deg']}]) | "
                    f"bloat_surf={struct['relative_bloat_surface']:.2f}x | thick={struct['thickness_vs_gt']:.2f}x | "
                    f"pieces>=0.1%={struct['n_components_0p1pct']}/{struct['gt_n_components_0p1pct']} "
                    f"(>=1% {struct['n_major_components_1pct']}/{struct['gt_n_major_components_1pct']}, "
                    f"total {struct['n_components']}/{struct['gt_n_components']}) | wt={struct['is_watertight']} | "
                    f"DINO {d_front:.3f}->{d_novel:.3f} (drop={d_front - d_novel:+.3f})"
                )
                component_rows.append(
                    (
                        model_name.upper(),
                        render_component_colored_views(recon_glb, best_rot, comp_views, eval_size),
                        f"{struct['n_components_0p1pct']} pieces >=0.1% area\n({struct['n_components']} total)",
                    )
                )
            else:
                d_front_in = float(np.dot(rec_d[0], real_d[0]))
                s_front_in = float(np.dot(rec_s[0], real_s[0]))
                row.update(
                    {
                        "dinov2_front_vs_input": round(d_front_in, 4),
                        "siglip2_front_vs_input": round(s_front_in, 4),
                    }
                )
                sub = (
                    f"vox={struct[f'voxel_filled_fill_{vox_metric_res}']:.3f} | thick={struct['thickness_ratio']:.2f} | "
                    f"pieces={struct['n_components_0p1pct']}\n"
                    f"front DINO={d_front_in:.2f} ({align_info['alignment_mode']})"
                )
                print(
                    f"  [{model_name:8s}] align={align_info['alignment_mode']} "
                    f"(auto score={align_info['best_front_align_score']}, "
                    f"flip={align_info.get('flip_twin_used')}, patch [{align_info.get('patch_sim_twins')}]"
                    f"{' AMBIGUOUS-check manually' if align_info.get('mirror_ambiguous_check_manually') else ''}, "
                    f"auto_vs_override={align_info.get('auto_vs_override_deg')} deg) | "
                    f"vox_fill={struct[f'voxel_filled_fill_{vox_metric_res}']:.4f} | "
                    f"thick={struct['thickness_ratio']:.3f} | comps={struct['n_components']} | "
                    f"wt={struct['is_watertight']} | front DINO={d_front_in:.3f}"
                )

            metric_rows.append(row)
            sheet_rows.append((model_name.upper(), rec_views_hi, sub))

        if len(sheet_rows) > 0:
            save_multiview_sheet(case, views, sheet_rows, figures_dir / f"multiview_{case.case_id}{sheet_suffix}.png")
        if case.kind == "synthetic" and len(component_rows) > 1:
            save_multiview_sheet(case, comp_views, component_rows, figures_dir / f"components_{case.case_id}{sheet_suffix}.png")

    if not args.tag and not args.skip_selftests and gt_calibration:
        cal_path = results_dir / ("gt_voxel_calibration_full.json" if args.set == "full" else "gt_voxel_calibration.json")
        if partial and cal_path.exists():
            done = {e["case_id"] for e in gt_calibration}
            kept = [e for e in json.loads(cal_path.read_text(encoding="utf-8")) if e["case_id"] not in done]
            gt_calibration = sorted(kept + gt_calibration, key=lambda e: case_order.get(e["case_id"], len(case_order)))
        cal_path.write_text(json.dumps(gt_calibration, indent=2), encoding="utf-8")
    if metric_rows:
        df = pd.DataFrame(metric_rows)
        stem = f"3d_eval_{args.tag}" if args.tag else ("3d_eval_full" if args.set == "full" else "3d_eval_metrics")
        out_csv = results_dir / f"{stem}.csv"
        if partial and out_csv.exists():
            # A --cases / --runs run replaces only the (case, model) rows it scored
            old = pd.read_csv(out_csv)
            done = set(zip(df["case_id"], df["model"]))
            old = old[[(c, m) not in done for c, m in zip(old["case_id"], old["model"])]]
            df = pd.concat([old, df], ignore_index=True)
            model_order = {m: i for i, m in enumerate(dict.fromkeys(list(cfg["evaluation"]["models"]) + models))}
            df = df.sort_values(
                by=["case_id", "model"],
                key=lambda s: s.map(case_order if s.name == "case_id" else model_order).fillna(len(case_order)),
                kind="stable",
            ).reset_index(drop=True)
        df.to_csv(out_csv, index=False)
        print(f"\nSaved {len(df)} evaluated reconstructions -> {out_csv}")


if __name__ == "__main__":
    main()
