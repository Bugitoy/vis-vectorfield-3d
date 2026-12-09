"""Step 2.2 secondary diagnostic: ICP + Chamfer distance / F-score on the synthetic cases.

The usual shape scores for single-image 3D reconstruction are the Chamfer distance and the F-score
at a distance threshold (Tatarchenko et al., "What Do Single-view 3D Reconstruction Networks
Learn?", CVPR 2019), computed after registering the reconstruction to the ground truth, usually by
ICP. This benchmark uses ICP-free metrics instead (input-view registration, voxel IoU, thickness,
bloat, pieces, multi-view similarity, task probes). This module computes the classic scores
anyway, to show where they agree with the task outcomes and where they mislead.

Two registrations:
  pose  the evaluation's own pose (rotation from results/3d_eval_*.csv), no ICP: the frame every
        other metric uses, with the input view facing the camera.
  icp   rigid point-to-point ICP in the evaluation frame, started as is and from each of the 24 cube
        rotations about the origin, keeping the lowest Chamfer distance: what a Chamfer-only pipeline would report.
        Nothing ties it to the input view; `icp_turn_deg` is its angle to the evaluation pose.

Each mesh is normalized as in evaluate_3d.py (after rotation: bounding-box centre at the origin,
largest vertex radius 1), and N points are sampled on each surface. Distances are in units of
that radius (the GT spans about 2).

  accuracy      mean distance from reconstruction points to the GT surface samples
  completeness  mean distance from GT points to the reconstruction samples
  chamfer       (accuracy + completeness) / 2
  f_<tau>       precision = share of reconstruction points within tau of the GT, recall = share of
                GT points within tau of the reconstruction, F = 2PR / (P + R); tau = 0.02 and
                0.05 (1% and 2.5% of the GT's span)

Calibration (on the GT itself; the task probes use the same references, so their task impact is
known): a perfect shape with a 10 deg pose error (6: +-10 deg about x, y, z; harmless for every
task), the GT mirrored in depth and flattened to a 10% relief (both break the depth check), the
surface pushed out 0.05 along its normals (a tube of radius r becomes r + 0.05, and surfaces
closer than 0.1 merge: thickened, fused tubes) and the GT's convex hull (the extreme blob), plus a second independent surface sample as the noise floor. If a relief or a mirror
scores as well as a 10 deg pose error, the score cannot see the failure the tasks care about. The
relief, mirror and blobs are also scored after ICP (relief and mirror from all 25 starts), as a
Chamfer-only pipeline would, and compared with the runs that keep depth.

Usage:
    uv run python -m src.eval.geometry_secondary               # pilot cases and their Step 1.3b runs
    uv run python -m src.eval.geometry_secondary --set full    # the 12-scene Pass 2 suite
    uv run python -m src.eval.geometry_secondary --report      # only rebuild the markdown from the CSVs
Writes results/geometry_secondary{,_full}.csv (one row per reconstruction),
results/geometry_secondary_calibration{,_full}.csv and results/geometry_secondary{,_full}.md.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import spearmanr

from src.eval.multiview_render import generate_24_cube_rotations, rotation_angle_deg
from src.reconstruct.pilot_cases import PILOT_FIVE, PilotCase, synthetic_cases

RESULTS = Path("results")
ABL = RESULTS / "ablations"
EVAL_CSVS = {
    "baseline": RESULTS / "3d_eval_metrics.csv",
    "seeds": ABL / "3d_eval_seeds.csv",
    "multiview": ABL / "3d_eval_multiview.csv",
    "settings": ABL / "3d_eval_settings.csv",
}
FULL_EVAL_CSVS = {"baseline": RESULTS / "3d_eval_full.csv"}
N_POINTS = 20000  # per surface, for the scores
N_ICP = 4000  # reconstruction points used inside ICP
ICP_ITERS = 40
TAUS = (0.02, 0.05)
THICKEN = 0.05
SEED = 42


def _parse_rot(spec: str) -> np.ndarray:
    return Rotation.from_euler("xyz", [float(x) for x in str(spec).split()], degrees=True).as_matrix()


def _cases(case_set: str) -> list[PilotCase]:
    return [c for c in PILOT_FIVE if c.kind == "synthetic"] if case_set == "pilot" else synthetic_cases()


def _sample(glb: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vertices, N surface points and their face normals, in the GLB's own frame."""
    mesh = trimesh.load(glb, force="mesh")
    pts, face = trimesh.sample.sample_surface(mesh, N_POINTS, seed=SEED)
    return np.asarray(mesh.vertices, dtype=np.float64), np.asarray(pts, dtype=np.float64), mesh.face_normals[face]


def _frame(verts: np.ndarray, pts: np.ndarray, lin: np.ndarray | None = None) -> np.ndarray:
    """Apply a linear map, then normalize like evaluate_3d (bbox centre at 0, max vertex radius 1)."""
    if lin is not None:
        verts, pts = verts @ lin.T, pts @ lin.T
    c = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
    r = max(float(np.linalg.norm(verts - c, axis=1).max()), 1e-9)
    return (pts - c) / r


def scores(rec: np.ndarray, gt: np.ndarray, gt_tree: cKDTree) -> dict:
    d_rec = gt_tree.query(rec)[0]  # reconstruction -> GT
    d_gt = cKDTree(rec).query(gt)[0]  # GT -> reconstruction
    out = {"accuracy": float(d_rec.mean()), "completeness": float(d_gt.mean())}
    out["chamfer"] = 0.5 * (out["accuracy"] + out["completeness"])
    for tau in TAUS:
        p, r = float((d_rec <= tau).mean()), float((d_gt <= tau).mean())
        out[f"precision_{tau}"], out[f"recall_{tau}"] = p, r
        out[f"f_{tau}"] = 0.0 if p + r == 0 else 2 * p * r / (p + r)
    return out


def icp(src: np.ndarray, gt: np.ndarray, gt_tree: cKDTree, rot0: np.ndarray, t0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rigid point-to-point ICP (Kabsch): returns R, t with x -> R x + t, starting from rot0, t0."""
    rot, t = rot0.copy(), t0.copy()
    for _ in range(ICP_ITERS):
        moved = src @ rot.T + t
        match = gt[gt_tree.query(moved)[1]]
        mu_s, mu_m = moved.mean(axis=0), match.mean(axis=0)
        u, _, vt = np.linalg.svd((moved - mu_s).T @ (match - mu_m))
        d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
        step = vt.T @ d @ u.T
        rot, t = step @ rot, step @ t + mu_m - step @ mu_s
        if np.allclose(step, np.eye(3), atol=1e-7):
            break
    return rot, t


def best_icp(pts: np.ndarray, gt: np.ndarray, gt_tree: cKDTree, all_starts: bool = True) -> tuple[str, dict, np.ndarray]:
    """Lowest-Chamfer ICP over starts in the current frame (as is, and the 24 cube rotations about the origin)."""
    sub = pts[np.random.default_rng(SEED).choice(len(pts), N_ICP, replace=False)]
    starts = [("eval", np.eye(3))] + ([(f"cube{i}", r) for i, r in enumerate(generate_24_cube_rotations())] if all_starts else [])
    best = None
    for name, rot0 in starts:
        rot, t = icp(sub, gt, gt_tree, rot0, np.zeros(3))
        s = scores(pts @ rot.T + t, gt, gt_tree)
        if best is None or s["chamfer"] < best[1]["chamfer"]:
            best = (name, s, rot)
    return best


def score_reconstruction(glb: Path, eval_rot: np.ndarray, gt: np.ndarray, gt_tree: cKDTree) -> dict:
    verts, pts, _ = _sample(glb)
    rec = _frame(verts, pts, eval_rot)  # the evaluation's frame
    row = {f"pose_{k}": v for k, v in scores(rec, gt, gt_tree).items()}
    name, s, rot = best_icp(rec, gt, gt_tree)
    row |= {f"icp_{k}": v for k, v in s.items()}
    row |= {"icp_start": name, "icp_turn_deg": round(rotation_angle_deg(rot, np.eye(3)), 1)}
    return row


ICP_REFS = {"depth_mirror": True, "relief_10pct": True, f"thickened_{THICKEN}": False, "convex_hull": False}  # all starts?


def calibrate(cases: list[PilotCase]) -> pd.DataFrame:
    rows = []
    for case in cases:
        mesh = trimesh.load(case.gt_glb, force="mesh")
        verts, pts, normals = _sample(case.gt_glb)
        gt = _frame(verts, pts)
        tree = cKDTree(gt)
        resampled = np.asarray(trimesh.sample.sample_surface(mesh, N_POINTS, seed=SEED + 1)[0])
        refs: dict[str, np.ndarray] = {"resampled": _frame(verts, resampled)}  # sampling-noise floor
        for axis in "yxz":
            for sign in (1, -1):
                rot = Rotation.from_euler(axis, 10.0 * sign, degrees=True).as_matrix()
                refs[f"pose_error_10deg_{axis}{'+' if sign > 0 else '-'}"] = _frame(verts, pts, rot)
        refs["depth_mirror"] = _frame(verts, pts, np.diag([1.0, 1.0, -1.0]))
        refs["relief_10pct"] = _frame(verts, pts, np.diag([1.0, 1.0, 0.1]))
        refs[f"thickened_{THICKEN}"] = gt + THICKEN * normals  # pushed out in the GT's own frame
        hull_pts = np.asarray(trimesh.sample.sample_surface(mesh.convex_hull, N_POINTS, seed=SEED)[0])
        refs["convex_hull"] = _frame(verts, hull_pts)
        for ref, rec in refs.items():
            row = {"case_id": case.case_id, "reference": ref, **scores(rec, gt, tree)}
            msg = ""
            if ref in ICP_REFS:  # what a Chamfer-only pipeline would see
                name, s, rot = best_icp(rec, gt, tree, all_starts=ICP_REFS[ref])
                row |= {f"icp_{k}": v for k, v in s.items()}
                row |= {"icp_start": name, "icp_turn_deg": round(rotation_angle_deg(rot, np.eye(3)), 1)}
                msg = f" | after ICP: chamfer {s['chamfer']:.4f} (turn {row['icp_turn_deg']:.0f} deg)"
            rows.append(row)
            print(f"  {case.case_id:30s} {ref:22s} chamfer {row['chamfer']:.4f} | F@0.02 {row['f_0.02']:.2f} | "
                  f"F@0.05 {row['f_0.05']:.2f}{msg}")
    return pd.DataFrame(rows)


def run_all(cases: list[PilotCase], eval_csvs: dict[str, Path]) -> pd.DataFrame:
    syn = {c.case_id: c for c in cases}
    gts: dict[str, tuple[np.ndarray, cKDTree]] = {}
    rows = []
    for tag, csv in eval_csvs.items():
        if not csv.exists():
            continue
        df = pd.read_csv(csv)
        for _, r in df[df["case_id"].isin(syn)].iterrows():
            case = syn[r["case_id"]]
            if case.case_id not in gts:
                verts, pts, _ = _sample(case.gt_glb)
                gt = _frame(verts, pts)
                gts[case.case_id] = (gt, cKDTree(gt))
            gt, tree = gts[case.case_id]
            res = score_reconstruction(Path(r["recon_glb"]), _parse_rot(r["align_rot_euler_xyz_deg"]), gt, tree)
            rows.append({"tag": tag, "label": r["model"], "model": r["model"].split("_")[0], "case_id": case.case_id,
                         "recon_glb": r["recon_glb"], **res})
            print(f"  [{tag}] {r['model']:18s} {case.case_id:30s} pose: chamfer {res['pose_chamfer']:.4f} "
                  f"F@0.05 {res['pose_f_0.05']:.2f} | icp: chamfer {res['icp_chamfer']:.4f} F@0.05 "
                  f"{res['icp_f_0.05']:.2f} (turn {res['icp_turn_deg']:.0f} deg from {res['icp_start']})")
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------------
# Comparison with the benchmark's own metrics and the task outcomes
# --------------------------------------------------------------------------------------------
MODEL_TXT = {"tripo": "Tripo v3", "meshy": "Meshy 7.5", "trellis2": "TRELLIS.2", "hunyuan3d": "Hunyuan3D-2.1"}
LEVEL_PTS = {"pass": 2, "degraded": 1, "broken": 0}


def _task_summary(case_set: str) -> pd.DataFrame:
    """Per run: Pass/Degraded/Broken counts, mean level (pass 2, degraded 1, broken 0), depth level."""
    path = RESULTS / ("figure_task_matrix_full.csv" if case_set == "full" else "figure_task_matrix.csv")
    if not path.exists():
        return pd.DataFrame(columns=["tag", "label", "case_id"])
    m = pd.read_csv(path, keep_default_na=False)
    m = m[m["level"].isin(list(LEVEL_PTS))]
    g = m.groupby(["tag", "label", "case_id"])
    out = pd.DataFrame({
        "task_pdb": g["level"].apply(lambda s: f"{(s == 'pass').sum()}/{(s == 'degraded').sum()}/{(s == 'broken').sum()}"),
        "task_score": g["level"].apply(lambda s: float(s.map(LEVEL_PTS).mean())),
    }).reset_index()
    depth = m[m["task"] == "depth_occlusion"][["tag", "label", "case_id", "level"]].rename(columns={"level": "depth_level"})
    return out.merge(depth, on=["tag", "label", "case_id"], how="left")


def _rho(a: pd.Series, b: pd.Series) -> str:
    ok = a.notna() & b.notna()
    if ok.sum() < 5:
        return "–"
    r, p = spearmanr(a[ok], b[ok])
    return f"{r:+.2f} (p {p:.2g}, n {int(ok.sum())})"


# (column, sign so that higher = better, label); the last three are this benchmark's own metrics
PAIR_SCORES = [
    ("icp_chamfer", -1, "Chamfer, icp"),
    ("pose_chamfer", -1, "Chamfer, pose"),
    ("icp_f_0.05", 1, "F@0.05, icp"),
    ("pose_f_0.05", 1, "F@0.05, pose"),
    ("pose_f_0.02", 1, "F@0.02, pose"),
    ("best_dilated_voxel_iou", 1, "Voxel IoU (this benchmark)"),
    ("thickness_err", -1, "Thickness error, abs(log thickness) (this benchmark)"),
    ("dinov2_front_to_novel_drop", -1, "DINOv2 front-to-novel drop (this benchmark)"),
]


def _pairs(base: pd.DataFrame, col: str, sign: int) -> tuple[int, int, list]:
    """Within each case: does the run with the better score also have the better task score?"""
    agree, disagree, examples = 0, 0, []
    for case_id, g in base.groupby("case_id", sort=False):
        g = g.dropna(subset=["task_score", col])
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.iloc[i], g.iloc[j]
                dt, ds = a["task_score"] - b["task_score"], sign * (a[col] - b[col])
                if dt == 0 or ds == 0:
                    continue
                if np.sign(dt) == np.sign(ds):
                    agree += 1
                else:
                    disagree += 1
                    examples.append((case_id, a, b) if ds > 0 else (case_id, b, a))  # (better score, better tasks)
    return agree, disagree, examples


def render_markdown(case_set: str, cal: pd.DataFrame, rec: pd.DataFrame, evals: pd.DataFrame) -> str:
    full = case_set == "full"
    suffix = "_full" if full else ""
    md = [
        "# Secondary geometry diagnostic: ICP + Chamfer / F-score" + (" (Pass 2 benchmark)" if full else " (pilot)"),
        "",
        "Generated by `src/eval/geometry_secondary.py" + (" --set full" if full else "") + "` (method in its docstring). "
        "Distances are in units of the normalized radius (the GT spans about 2). **pose** = the evaluation's own pose, "
        "input view facing the camera; **icp** = the lowest Chamfer over ICP runs from that pose and the 24 cube rotations, "
        "as a Chamfer-only pipeline would report it. Lower Chamfer and higher F are better.",
        "",
    ]
    base = pd.DataFrame()
    if not rec.empty:
        tasks = _task_summary(case_set)
        ev = evals[["tag", "model", "case_id", "thickness_vs_gt", "relative_bloat_surface", "best_dilated_voxel_iou",
                    "dinov2_front_to_novel_drop"]].rename(columns={"model": "label"})
        df = rec.merge(ev, on=["tag", "label", "case_id"], how="left").merge(tasks, on=["tag", "label", "case_id"], how="left")
        df["thickness_err"] = np.abs(np.log(df["thickness_vs_gt"].clip(lower=1e-3)))
        base = df[df["tag"] == "baseline"]

    md += [
        "## Calibration: what the scores say about failures with known task impact",
        "",
        "Copies of the GT scored against the GT. A 10° pose error is harmless for every task (it is the pass bar of the task "
        "probes); a depth mirror or a 10% relief breaks the depth check; thickening (surface pushed out "
        f"{THICKEN} along its normals, so surfaces closer than {2 * THICKEN:g} merge) and the convex hull are blobs. The floor is a second, independent sample "
        "of the GT surface (sampling noise only).",
        "",
        "### In the evaluation's pose",
        "",
        "✗ marks a failure that scores at least as well as the harmless 10° pose error (mean of 6).",
        "",
        "| Case | Chamfer: floor | 10° pose | relief | mirror | thickened | hull | F@0.02: 10° pose | relief | mirror | thickened | hull |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    cal = cal.copy()
    cal["ref"] = cal["reference"].str.replace(r"pose_error_10deg_.*", "pose", regex=True)
    refs = ["pose", "relief_10pct", "depth_mirror", f"thickened_{THICKEN}", "convex_hull"]
    misses = {r: 0 for r in refs[1:]}
    for case_id, c in cal.groupby("case_id", sort=False):
        mean = c.groupby("ref")[["chamfer", "f_0.02"]].mean()
        cells_c, cells_f = [f"{mean.loc['resampled', 'chamfer']:.3f}"], []
        for ref in refs:
            ch, f = mean.loc[ref, "chamfer"], mean.loc[ref, "f_0.02"]
            mark_c = " ✗" if ref != "pose" and ch <= mean.loc["pose", "chamfer"] else ""
            mark_f = " ✗" if ref != "pose" and f >= mean.loc["pose", "f_0.02"] else ""
            if ref != "pose" and (mark_c or mark_f):
                misses[ref] += 1
            cells_c.append(f"{ch:.3f}{mark_c}")
            cells_f.append(f"{f:.2f}{mark_f}")
        md.append(f"| {case_id} | " + " | ".join(cells_c) + " | " + " | ".join(cells_f) + " |")
    n = cal["case_id"].nunique()
    md += ["", f"Scoring at least as well as a harmless 10° pose error (Chamfer or F@0.02), out of {n} cases: relief "
           f"{misses['relief_10pct']}, depth mirror {misses['depth_mirror']}, thickened {misses[f'thickened_{THICKEN}']}, "
           f"convex hull {misses['convex_hull']}.", ""]

    md += ["### After ICP, as a Chamfer-only pipeline would score them", "",
           "Relief and mirror: lowest Chamfer over ICP from the pose and the 24 cube rotations; blobs: ICP from the pose. "
           "\"Beats\" counts this case's single-view runs that keep depth (depth check Pass or Degraded) whose own ICP "
           "Chamfer is no better: a Chamfer-only ranking would put the depth-destroying copy at or above them. For the "
           "thickened copy (tubes fused) it counts all of the case's single-view runs.", "",
           "| Case | Relief: pose → ICP (turn) | beats | Mirror: pose → ICP (turn) | beats | Thickened ICP | Hull ICP | Runs keeping depth (ICP Chamfer) |",
           "|---|---|---|---|---|---|---|---|"]
    beat_tot = {"relief_10pct": 0, "depth_mirror": 0}
    kept_tot = thick_beat = runs_tot = 0
    for case_id, c in cal.groupby("case_id", sort=False):
        c = c.set_index("reference")
        kept = base[(base["case_id"] == case_id) & base["depth_level"].isin(["pass", "degraded"])] if not base.empty else base
        kept_tot += len(kept)
        cells = []
        for ref in ("relief_10pct", "depth_mirror"):
            r = c.loc[ref]
            beats = int((kept["icp_chamfer"] >= r["icp_chamfer"]).sum()) if len(kept) else 0
            beat_tot[ref] += beats
            cells += [f"{r['chamfer']:.3f} → {r['icp_chamfer']:.3f} ({r['icp_turn_deg']:.0f}°)", f"{beats} of {len(kept)}"]
        thick = c.loc[f"thickened_{THICKEN}", "icp_chamfer"]
        runs_case = base[base["case_id"] == case_id] if not base.empty else base
        k = int((runs_case["icp_chamfer"] >= thick).sum()) if len(runs_case) else 0
        thick_beat, runs_tot = thick_beat + k, runs_tot + len(runs_case)
        cells += [f"{thick:.3f} (beats {k} of {len(runs_case)})", f"{c.loc['convex_hull', 'icp_chamfer']:.3f}"]
        runs = ", ".join(f"{MODEL_TXT.get(k['model'], k['model'])} {k['icp_chamfer']:.3f}" for _, k in kept.iterrows()) or "–"
        md.append(f"| {case_id} | " + " | ".join(cells) + f" | {runs} |")
    md += ["", f"Over all cases, an ICP-registered relief scores at least as well as {beat_tot['relief_10pct']} of {kept_tot} "
           f"single-view runs that keep depth, and an ICP-registered mirror as well as {beat_tot['depth_mirror']} of {kept_tot}. "
           f"The thickened copy scores at least as well as {thick_beat} of {runs_tot} single-view runs. Mirror vs. floor shows "
           "where a mirror is just a rotation of the shape (a symmetric field): there ICP undoes it, and only the input-view "
           "frame can tell that depth was reversed.", ""]

    if rec.empty:
        return "\n".join(md)

    md += ["## Single-view reconstructions", "",
           "Tasks = Pass/Degraded/Broken over the case's applicable tasks in the viewer-task matrix; Depth = its depth/occlusion level.", "",
           "| Case | Model | Chamfer pose | F@0.05 pose | Chamfer icp | F@0.05 icp | ICP turn | Thickness | Bloat | Tasks P/D/B | Depth |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in base.iterrows():
        pdb = "–" if pd.isna(r.get("task_pdb")) else r["task_pdb"]
        depth = "–" if pd.isna(r.get("depth_level")) else r["depth_level"]
        md.append(f"| {r['case_id']} | {MODEL_TXT.get(r['model'], r['model'])} | {r['pose_chamfer']:.3f} | {r['pose_f_0.05']:.2f} | "
                  f"{r['icp_chamfer']:.3f} | {r['icp_f_0.05']:.2f} | {r['icp_turn_deg']:.0f}° | {r['thickness_vs_gt']:.2f}x | "
                  f"{r['relative_bloat_surface']:.2f}x | {pdb} | {depth} |")

    md += ["", "## Do the scores rank runs the way the tasks do?", "",
           "Within each case, every pair of single-view runs with different task scores (mean over applicable tasks: pass 2, "
           "degraded 1, broken 0) is checked: does the run with the better score also support the tasks better? Pairs with "
           "equal task scores are skipped. Thickness is not independent of the tasks: a relief under 0.35x caps or breaks "
           "several of them.", "",
           "| Score | Agrees | Disagrees | Agreement |", "|---|---|---|---|"]
    for col, sign, name in PAIR_SCORES:
        a, d, _ = _pairs(base, col, sign)
        md.append(f"| {name} | {a} | {d} | {a / max(a + d, 1):.0%} |")
    _, _, examples = _pairs(base, "icp_chamfer", -1)
    if examples:
        md += ["", "Pairs where the lower ICP Chamfer goes with the worse task outcome:", "",
               "| Case | Lower Chamfer (icp) | Its tasks P/D/B, thickness, bloat | Better tasks | Its tasks P/D/B, thickness, bloat |",
               "|---|---|---|---|---|"]
        for case_id, w, l in examples:
            md.append(f"| {case_id} | {MODEL_TXT.get(w['model'], w['model'])} ({w['icp_chamfer']:.3f}) | {w['task_pdb']}, "
                      f"{w['thickness_vs_gt']:.2f}x, {w['relative_bloat_surface']:.2f}x | {MODEL_TXT.get(l['model'], l['model'])} "
                      f"({l['icp_chamfer']:.3f}) | {l['task_pdb']}, {l['thickness_vs_gt']:.2f}x, {l['relative_bloat_surface']:.2f}x |")

    depth_pts = base["depth_level"].map(LEVEL_PTS)
    md += ["", "Pooled over all single-view runs (Spearman; sign flipped where lower is better, so positive = agrees). Case "
           "difficulty inflates these: every model scores badly on some scenes on every measure.", "",
           "| Score | vs. task score | vs. depth level |", "|---|---|---|"]
    for col, sign, name in PAIR_SCORES:
        md.append(f"| {name} | {_rho(sign * base[col], base['task_score'])} | {_rho(sign * base[col], depth_pts)} |")

    turned = base[base["icp_turn_deg"] > 30]
    md += ["", f"ICP moves {len(turned)} of {len(base)} single-view runs more than 30° away from the input-view pose: the lowest "
           "Chamfer is reached with the input view no longer facing the camera.", ""]
    if not full:
        md += [f"Step 1.3b runs (seeds, multi-view, settings) are scored in `results/geometry_secondary{suffix}.csv` but not "
               "summarized here.", ""]
    return "\n".join(md)


def main() -> None:
    ap = argparse.ArgumentParser(description="ICP + Chamfer / F-score diagnostic on the synthetic cases.")
    ap.add_argument("--set", choices=["pilot", "full"], default="pilot",
                    help="pilot = the 3 Pass 1 scenes and their ablations; full = the 12-scene Pass 2 suite.")
    ap.add_argument("--report", action="store_true", help="Only rebuild the markdown from the saved CSVs.")
    args = ap.parse_args()
    cases = _cases(args.set)
    suffix = "_full" if args.set == "full" else ""
    eval_csvs = FULL_EVAL_CSVS if args.set == "full" else EVAL_CSVS
    cal_csv, rec_csv = RESULTS / f"geometry_secondary_calibration{suffix}.csv", RESULTS / f"geometry_secondary{suffix}.csv"
    if args.report:
        cal, rec = pd.read_csv(cal_csv), pd.read_csv(rec_csv)
    else:
        print("Calibration (GT copies):")
        cal = calibrate(cases)
        cal.to_csv(cal_csv, index=False)
        print("Reconstructions:")
        rec = run_all(cases, eval_csvs)
        rec.to_csv(rec_csv, index=False)
    evals = pd.concat([pd.read_csv(p).assign(tag=t) for t, p in eval_csvs.items() if p.exists()], ignore_index=True)
    md = RESULTS / f"geometry_secondary{suffix}.md"
    md.write_text(render_markdown(args.set, cal, rec, evals), encoding="utf-8")
    print(f"Wrote {md}" if args.report else f"Wrote {rec_csv} ({len(rec)} rows), {cal_csv} and {md}")


if __name__ == "__main__":
    main()
