"""Step 1.4: Render-based task probes for the synthetic cases (speed comparison, depth order).

Forsberg, Chen & Laidlaw (IEEE TVCG 2009) asked, among others, "is the vector field moving faster
at point A than at point B?". These probes ask that question of an aligned reconstruction for many
point pairs at once, with the GT render as the answer key, and ask the same of depth ("is A closer
to the viewer than B?", the 3D depth/occlusion check):

  1. Render GT and the aligned reconstruction (rotation from the evaluation CSV) from the 5
     canonical views with the evaluation's renderer: RGB + per-pixel camera distance.
  2. Content-frame each render (crop to the silhouette, pad to a square, 128 px): generators only
     reproduce the input up to 2D scale and position.
  3. Speed: map each pixel's colour back to the GT speed colormap (blue -> cyan -> yellow -> red; by hue,
     so shading and the lighting's white do not matter). Grey/white/off-colormap pixels carry no
     speed.
  4. Split the frame into 8 x 8 cells (16 px: the regions the tasks compare, e.g. vortex core vs.
     outer tubes; with 16 x 16 cells a perfect shape with a 10 deg pose error scored at chance on
     the arrows); take each cell's median speed and median depth.
  5. For every pair of cells whose GT values clearly differ (speed by >= 0.25 of the colormap,
     depth by >= 0.30 of the unit-sphere radius), check that the reconstruction orders them the
     same way. A near-tie in the reconstruction counts 0.5 (a viewer could not tell). Accuracy 1.0 =
     every comparison answered correctly; 0.5 = chance; < 0.5 = systematically reversed.

Speed coverage = share of GT speed-coloured cells the reconstruction also colours.

Calibration (`--calibrate`, runs on the GT itself) brackets what the numbers mean per case: an
exact copy (1.0), a perfect shape with a 10 deg pose error (6 perturbations: +-10 deg yaw, pitch,
roll; the realistic best, since alignment is never exact), the GT mirrored in depth, and the GT
flattened to a 10% relief (the two single-view failure modes). src/tasks/taxonomy.py turns these
into per-case Pass/Broken thresholds.

Usage:
    uv run python -m src.tasks.task_probes --calibrate
    uv run python -m src.tasks.task_probes          # all synthetic runs in the evaluation CSVs
    uv run python -m src.tasks.task_probes --set full --calibrate && uv run python -m src.tasks.task_probes --set full
Writes results/task_probes.csv (and results/task_probes_calibration.csv); with --set full, the
12-scene Pass 2 suite from results/3d_eval_full.csv -> results/task_probes_full.csv (and
results/task_probes_calibration_full.csv)
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
import yaml
from PIL import Image
from scipy.spatial.transform import Rotation

from src.benchmark.vector_fields import _make_speed_ctf
from src.eval.multiview_render import GLBSceneRenderer, extract_silhouette_mask
from src.reconstruct.pilot_cases import PILOT_FIVE, PilotCase, synthetic_cases

RESULTS = Path("results")
EVAL_CSVS = {
    "baseline": RESULTS / "3d_eval_metrics.csv",
    "seeds": RESULTS / "ablations" / "3d_eval_seeds.csv",
    "multiview": RESULTS / "ablations" / "3d_eval_multiview.csv",
    "settings": RESULTS / "ablations" / "3d_eval_settings.csv",
}
FULL_EVAL_CSVS = {  # single-view runs, plus four input views, the clutter-removed (oracle) inputs and flat shading
    "baseline": RESULTS / "3d_eval_full.csv",
    "multiview": RESULTS / "ablations" / "3d_eval_multiview.csv",
    "noclutter": RESULTS / "ablations" / "3d_eval_noclutter.csv",
    "flat": RESULTS / "ablations" / "3d_eval_flat.csv",
}
RENDER = 256
FRAME = 128
SPEED_GRID, DEPTH_GRID = 8, 8
SPEED_GAP, SPEED_TIE = 0.25, 0.05
DEPTH_GAP, DEPTH_TIE = 0.30, 0.02
MIN_SAT, MIN_VAL = 0.20, 0.10


def _hue_deg(rgb: np.ndarray) -> np.ndarray:
    """Hue in degrees, unwrapped so reds just below 360 become small negatives (this colormap runs
    blue 228 -> cyan 192 -> yellow 50 -> red 18 -> crimson -6). Hue ignores shading and the white
    the renderer's lighting mixes in, which chromaticity does not."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(axis=-1), rgb.min(axis=-1)
    c = np.maximum(mx - mn, 1e-9)
    h = np.where(mx == r, ((g - b) / c) % 6, np.where(mx == g, (b - r) / c + 2, (r - g) / c + 4)) * 60.0
    return np.where(h > 300.0, h - 360.0, h)


def _speed_lut(n: int = 512) -> tuple[np.ndarray, np.ndarray]:
    ctf = _make_speed_ctf(0.0, 1.0)
    t = np.linspace(0.0, 1.0, n)
    hue = _hue_deg(np.array([ctf.GetColor(float(x)) for x in t]))
    if not np.all(np.diff(hue) < 0):
        raise RuntimeError("speed colormap hue is not monotonic; hue inversion would be ambiguous")
    return t, hue


LUT_T, LUT_HUE = _speed_lut()
HUE_SLACK = 15.0  # degrees beyond the colormap's ends still read as its end colours


def color_to_speed(rgb: np.ndarray) -> np.ndarray:
    """HxWx3 uint8 -> HxW speed in [0, 1] by inverting the GT colormap's hue; NaN where the colour
    encodes no speed (grey, white, black, or a hue the colormap never uses, e.g. purple)."""
    x = rgb.astype(np.float64) / 255.0
    mx, mn = x.max(axis=-1), x.min(axis=-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0.0)
    hue = _hue_deg(x)
    lo, hi = LUT_HUE[-1], LUT_HUE[0]
    t = np.interp(-np.clip(hue, lo, hi), -LUT_HUE, LUT_T)  # np.interp needs increasing x
    ok = (sat >= MIN_SAT) & (mx >= MIN_VAL) & (hue >= lo - HUE_SLACK) & (hue <= hi + HUE_SLACK)
    return np.where(ok, t, np.nan)


def frame_arrays(mask: np.ndarray, *arrays: np.ndarray, size: int = FRAME, margin: float = 0.04) -> list[np.ndarray]:
    """Crop to the silhouette's bounding box, pad to a centred square, resample to size x size
    (nearest), as `frame_to_content` does for the front score. Background -> NaN / False."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return [np.full((size, size), np.nan) for _ in arrays] + [np.zeros((size, size), bool)]
    cx, cy = 0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * margin) + 1
    grid = (np.arange(size) + 0.5) / size * side - side / 2
    gx = np.round(cx + grid).astype(int)
    gy = np.round(cy + grid).astype(int)
    inside = (gy[:, None] >= 0) & (gy[:, None] < mask.shape[0]) & (gx[None, :] >= 0) & (gx[None, :] < mask.shape[1])
    gyc, gxc = np.clip(gy, 0, mask.shape[0] - 1), np.clip(gx, 0, mask.shape[1] - 1)
    out = []
    for a in arrays:
        s = a[gyc[:, None], gxc[None, :]].astype(np.float64)
        s[~inside] = np.nan
        out.append(s)
    m = mask[gyc[:, None], gxc[None, :]] & inside
    return out + [m]


def cell_medians(values: np.ndarray, grid: int, min_px: int = 3) -> np.ndarray:
    h = values.shape[0] // grid
    cells = values[: h * grid, : h * grid].reshape(grid, h, grid, h).transpose(0, 2, 1, 3).reshape(grid * grid, -1)
    n = np.isfinite(cells).sum(axis=1)
    with np.errstate(all="ignore"):
        med = np.nanmedian(np.where(n[:, None] > 0, cells, 0.0), axis=1)
    return np.where(n >= min_px, med, np.nan)


def pair_accuracy(gt: np.ndarray, rec: np.ndarray, gap: float, tie: float) -> tuple[float, int]:
    """Share of clearly-different GT cell pairs the reconstruction orders the same way (tie = 0.5).
    Pairs where the reconstruction has no value count as wrong (the viewer cannot answer)."""
    have_gt = np.isfinite(gt)
    i, j = np.triu_indices(len(gt), k=1)
    keep = have_gt[i] & have_gt[j]
    i, j = i[keep], j[keep]
    dg = gt[i] - gt[j]
    clear = np.abs(dg) >= gap
    i, j, dg = i[clear], j[clear], dg[clear]
    if len(dg) == 0:
        return float("nan"), 0
    dr = rec[i] - rec[j]
    score = np.where(~np.isfinite(dr), 0.0, np.where(np.abs(dr) <= tie, 0.5, (np.sign(dr) == np.sign(dg)).astype(float)))
    return float(score.mean()), int(len(dg))


def render_cells(renderer: GLBSceneRenderer, views: list[dict], rot: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    renderer.set_rotation(rot)
    out = {}
    for v in views:
        rgb = np.asarray(renderer.render_view(float(v["azimuth"]), float(v["elevation"]), size=(RENDER, RENDER)))
        depth = renderer.render_depth(float(v["azimuth"]), float(v["elevation"]), size=(RENDER, RENDER))
        mask = extract_silhouette_mask(Image.fromarray(rgb)) | np.isfinite(depth)
        speed = color_to_speed(rgb)
        speed_f, depth_f, _ = frame_arrays(mask, speed, depth)
        out[v["name"]] = (cell_medians(speed_f, SPEED_GRID), cell_medians(depth_f, DEPTH_GRID))
    return out


def probe(gt_cells: dict, rec_cells: dict) -> dict:
    row = {}
    for name, (gs, gd) in gt_cells.items():
        rs, rd = rec_cells[name]
        row[f"speed_acc_{name}"], row[f"speed_pairs_{name}"] = pair_accuracy(gs, rs, SPEED_GAP, SPEED_TIE)
        n_gt = int(np.isfinite(gs).sum())
        row[f"speed_coverage_{name}"] = float((np.isfinite(gs) & np.isfinite(rs)).sum() / n_gt) if n_gt else float("nan")
        row[f"depth_acc_{name}"], row[f"depth_pairs_{name}"] = pair_accuracy(gd, rd, DEPTH_GAP, DEPTH_TIE)
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}


def _parse_rot(spec: str) -> np.ndarray:
    return Rotation.from_euler("xyz", [float(x) for x in str(spec).split()], degrees=True).as_matrix()


def _views() -> list[dict]:
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text(encoding="utf-8"))
    return list(cfg["benchmark"]["canonical_views"])


def _transformed_gt(gt_glb: Path, out: Path, diag: tuple[float, float, float]) -> Path:
    mesh = trimesh.load(gt_glb, force="mesh")
    mesh.apply_transform(np.diag([*diag, 1.0]))
    mesh.export(out)
    return out


def _cases(case_set: str) -> list[PilotCase]:
    return [c for c in PILOT_FIVE if c.kind == "synthetic"] if case_set == "pilot" else synthetic_cases()


def calibrate(cases: list[PilotCase]) -> pd.DataFrame:
    views = _views()
    rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        for case in cases:
            gt_r = GLBSceneRenderer(case.gt_glb, size=(RENDER, RENDER))
            gt_cells = render_cells(gt_r, views, np.eye(3))
            refs = {"exact_copy": (case.gt_glb, np.eye(3))}
            for axis in "yxz":
                for sign in (1, -1):
                    rot = Rotation.from_euler(axis, 10.0 * sign, degrees=True).as_matrix()
                    refs[f"pose_error_10deg_{axis}{'+' if sign > 0 else '-'}"] = (case.gt_glb, rot)
            refs |= {
                "depth_mirror": (_transformed_gt(case.gt_glb, Path(d) / f"{case.case_id}_mirror.glb", (1, 1, -1)), np.eye(3)),
                "relief_10pct": (_transformed_gt(case.gt_glb, Path(d) / f"{case.case_id}_flat.glb", (1, 1, 0.1)), np.eye(3)),
            }
            for ref, (glb, rot) in refs.items():
                rec = GLBSceneRenderer(Path(glb), size=(RENDER, RENDER))
                rows.append({"case_id": case.case_id, "reference": ref, **probe(gt_cells, render_cells(rec, views, rot))})
                print(f"  {case.case_id:24s} {ref:18s} speed front {rows[-1]['speed_acc_front_0']:.2f} | "
                      f"depth front {rows[-1]['depth_acc_front_0']:.2f}, side {rows[-1]['depth_acc_side_90']:.2f}")
    return pd.DataFrame(rows)


def run_all(cases: list[PilotCase], eval_csvs: dict[str, Path]) -> pd.DataFrame:
    views = _views()
    syn = {c.case_id: c for c in cases}
    rows, gt_cache = [], {}
    for tag, csv in eval_csvs.items():
        if not csv.exists():
            continue
        df = pd.read_csv(csv)
        for _, r in df[df["case_id"].isin(syn)].iterrows():
            case = syn[r["case_id"]]
            if case.case_id not in gt_cache:
                gt_cache[case.case_id] = render_cells(GLBSceneRenderer(case.gt_glb, size=(RENDER, RENDER)), views, np.eye(3))
            rec = GLBSceneRenderer(Path(r["recon_glb"]), size=(RENDER, RENDER))
            res = probe(gt_cache[case.case_id], render_cells(rec, views, _parse_rot(r["align_rot_euler_xyz_deg"])))
            rows.append({"tag": tag, "label": r["model"], "case_id": case.case_id, "recon_glb": r["recon_glb"], **res})
            print(f"  [{tag}] {r['model']:18s} {case.case_id:24s} speed front {res['speed_acc_front_0']:.2f} "
                  f"(cov {res['speed_coverage_front_0']:.2f}) | depth front {res['depth_acc_front_0']:.2f}")
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Speed-comparison and depth-order task probes (synthetic cases).")
    ap.add_argument("--calibrate", action="store_true", help="Probe transformed copies of the GT instead.")
    ap.add_argument("--set", choices=["pilot", "full"], default="pilot",
                    help="pilot = the 3 Pass 1 scenes and their ablations; full = the Pass 2 synthetic suite (17 scenes).")
    args = ap.parse_args()
    cases = _cases(args.set)
    suffix = "_full" if args.set == "full" else ""
    out = RESULTS / (f"task_probes_calibration{suffix}.csv" if args.calibrate else f"task_probes{suffix}.csv")
    eval_csvs = FULL_EVAL_CSVS if args.set == "full" else EVAL_CSVS
    df = calibrate(cases) if args.calibrate else run_all(cases, eval_csvs)
    df.to_csv(out, index=False)
    print(f"Wrote {out} ({len(df)} rows)")


if __name__ == "__main__":
    main()
