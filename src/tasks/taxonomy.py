"""Steps 1.4 and 2.2: Viewer-task preservation table (Pillar 2).

Scores the reconstructions (default: the 5 pilot cases of Step 1.4 and their Step 1.3b variants;
--set full: the runs of the Pass 2 benchmark, every synthetic case with a run + the 2 real figures, and its
variants: four input views, clutter removed, flat shading)
on the five user tasks of

  A. Forsberg, J. Chen, D. H. Laidlaw, "Comparing 3D Vector Field Visualization Methods: A User
  Study", IEEE TVCG 15(6):1219-1226, 2009 (doi:10.1109/TVCG.2009.126)

(critical point detection and classification, advection, swirl detection, speed comparison), plus
a separate 3D depth/occlusion check, with one rubric:

  pass      the task can be answered correctly from rotated 3D views
  degraded  only partly answerable (e.g. from the front view only, partly fused or fragmented tubes,
            noisy depth or colour)
  broken    unanswerable or misleading (no structure left, a blob/box/cube, a flat relief for the
            depth check, depth or colour order reversed)
  n/a       the figure does not pose the task (e.g. no critical point in a vortex; no colour key)

How each cell is decided (`basis` column):
  probe     speed and depth on synthetic cases: src/tasks/task_probes.py asks "is A faster / closer
            than B?" for many point pairs, with the GT render as the answer key. Thresholds come
            from its calibration on the GT itself: pass = within 0.05 of a perfect shape with a
            10 deg pose error (front view AND rotated views); depth broken = reversed (front-view
            order below every 10 deg-perturbed copy AND closer to a depth-mirrored copy than to
            them, i.e. under the midpoint) or as flat as a 10% relief in rotated views, or
            thickness < 0.35x GT; speed broken = front-view order < 0.60 or < 50% of the coloured
            regions kept.
  measured  advection on the tube and line scenes, from piece counts (src/eval/evaluate_3d.py): pass = 75-150%
            of the GT's tubes kept as separate pieces and not shattered (<= 3x GT pieces in total);
            broken = tubes fused into <= 25% as many pieces AND thickened (bloat >= 1.3x), which
            hides them; else degraded.
  visual    the rest: configs/task_judgments.yaml (each with its reason). For a synthetic relief
            (thickness < 0.35x GT) a visual task is capped at degraded (readable from the front
            only).

Seed spread: measured and probe tasks are re-scored on the other two runs of each model; the
`seed_levels` column lists all three (seed 42 first) and the markdown marks unstable cells.

Usage:
    uv run python -m src.tasks.task_probes --calibrate && uv run python -m src.tasks.task_probes
    uv run python -m src.tasks.taxonomy
Writes results/figure_task_matrix.csv and results/figure_task_matrix.md

    uv run python -m src.tasks.task_probes --set full --calibrate && uv run python -m src.tasks.task_probes --set full
    uv run python -m src.tasks.taxonomy --set full
Writes results/figure_task_matrix_full.csv and results/figure_task_matrix_full.md. The pilot cases'
cells are the same as in the pilot table (same meshes); their seed brackets reuse the pilot seed runs.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.benchmark.vector_fields import CUE_GRID
from src.reconstruct.pilot_cases import PILOT_FIVE, benchmark_cases

RESULTS = Path("results")
ABL = RESULTS / "ablations"
EVAL_CSVS = {
    "baseline": RESULTS / "3d_eval_metrics.csv",
    "seeds": ABL / "3d_eval_seeds.csv",
    "multiview": ABL / "3d_eval_multiview.csv",
    "settings": ABL / "3d_eval_settings.csv",
    "cleaned": ABL / "3d_eval_cleaned.csv",
}
FULL_EVAL_CSVS = {"baseline": RESULTS / "3d_eval_full.csv", "seeds": ABL / "3d_eval_seeds.csv",
                  "multiview": ABL / "3d_eval_multiview.csv", "noclutter": ABL / "3d_eval_noclutter.csv",
                  "flat": ABL / "3d_eval_flat.csv"}
JUDGMENTS = Path("configs/task_judgments.yaml")

TASKS = {
    "critical_point_detection": "Critical point detection: is a given point a critical point?",
    "critical_point_classification": "Critical point classification: what type is it (source, sink, ...)?",
    "advection": "Advection: does an integral curve through A also pass through B?",
    "swirl": "Swirl detection: is there swirling movement at a given point?",
    "speed": "Speed comparison: is the field moving faster at A than at B?",
    "depth_occlusion": "3D depth/occlusion (separate check, not one of the 5 tasks): which of A, B is closer; do curves stay separated when rotated?",
}
SHORT = {
    "critical_point_detection": "CP detection",
    "critical_point_classification": "CP classification",
    "advection": "Advection",
    "swirl": "Swirl",
    "speed": "Speed comparison",
    "depth_occlusion": "Depth/occlusion check",
}

NO_CP_VORTEX = "n/a: no critical point (the vortex core is a line with upward axial flow)"
NO_CP_STENT = "n/a: no critical point (smooth axial flow through the vessel)"
NO_CP_REAL = "n/a: the figure marks no critical point, and there is no ground truth"
NO_SPEED_REAL = "n/a: no colour key; the figure's colours are not documented as speed"
BASIS = {  # case -> task -> how it is scored (or an n/a reason)
    "syn_swirl_vortex": {
        "critical_point_detection": NO_CP_VORTEX, "critical_point_classification": NO_CP_VORTEX,
        "advection": "measured", "swirl": "visual", "speed": "probe", "depth_occlusion": "probe",
    },
    "syn_curved_stent_flow": {
        "critical_point_detection": NO_CP_STENT, "critical_point_classification": NO_CP_STENT,
        "advection": "measured", "swirl": "visual", "speed": "probe", "depth_occlusion": "probe",
    },
    "syn_arrow_glyphs": {
        "critical_point_detection": "visual", "critical_point_classification": "visual",
        "advection": "visual", "swirl": "visual", "speed": "probe", "depth_occlusion": "probe",
    },
    "real_streamlines_vis2010": {
        "critical_point_detection": NO_CP_REAL, "critical_point_classification": NO_CP_REAL,
        "advection": "visual", "swirl": "n/a: no swirl region identifiable in the figure",
        "speed": NO_SPEED_REAL, "depth_occlusion": "visual",
    },
    "real_flow_loops_vis2009": {
        "critical_point_detection": NO_CP_REAL, "critical_point_classification": NO_CP_REAL,
        "advection": "visual", "swirl": "visual", "speed": NO_SPEED_REAL, "depth_occlusion": "visual",
    },
}
_LINES_CP = {  # marked (or, for the Lorenz lobes, implied) critical points; no-swirl cases read "no swirl"
    "critical_point_detection": "visual", "critical_point_classification": "visual",
    "advection": "measured", "swirl": "visual", "speed": "probe", "depth_occlusion": "probe",
}
_CORE = {"critical_point_detection": NO_CP_VORTEX, "critical_point_classification": NO_CP_VORTEX}
BASIS_PASS2 = {  # Step 2.2 synthetic cases. Advection is visual where piece counts say nothing (one sheet, glyphs).
    "syn_dipole_streamtubes": dict(_LINES_CP),
    "syn_vortex_ribbons": {**_CORE, "advection": "measured", "swirl": "visual", "speed": "probe", "depth_occlusion": "probe"},
    "syn_stream_surface": {**_CORE, "advection": "visual", "swirl": "visual", "speed": "probe", "depth_occlusion": "probe"},
    "syn_vortex_cone_glyphs": {**_CORE, "advection": "visual", "swirl": "visual", "speed": "probe", "depth_occlusion": "probe"},
    "syn_saddle_node_lines": dict(_LINES_CP),
    "syn_spiral_saddle": dict(_LINES_CP),
    "syn_lorenz_tangle": dict(_LINES_CP),
    "syn_swirl_vortex_clutter": dict(BASIS["syn_swirl_vortex"]),
    "syn_saddle_node_lines_clutter": dict(_LINES_CP),
    # Encoding grid (vector_fields.CUE_GRID): the same fields as lines, tubes and glyphs
    "syn_dipole_lines": dict(_LINES_CP),
    "syn_swirl_vortex_lines": dict(BASIS["syn_swirl_vortex"]),
    "syn_swirl_vortex_arrows": {**_CORE, "advection": "visual", "swirl": "visual", "speed": "probe", "depth_occlusion": "probe"},
    "syn_burgers_lines": {**_CORE, "advection": "measured", "swirl": "visual", "speed": "probe", "depth_occlusion": "probe"},
    "syn_burgers_tubes": {**_CORE, "advection": "measured", "swirl": "visual", "speed": "probe", "depth_occlusion": "probe"},
}
ENCODING_PAIRS = [  # the same field and pose drawn two ways
    ("Source-sink dipole", "syn_arrow_glyphs", "syn_dipole_streamtubes"),
    ("Swirl vortex", "syn_swirl_vortex", "syn_vortex_ribbons"),
    ("Burgers vortex", "syn_stream_surface", "syn_vortex_cone_glyphs"),
]
CLUTTER_PAIRS = [("syn_swirl_vortex", "syn_swirl_vortex_clutter"), ("syn_saddle_node_lines", "syn_saddle_node_lines_clutter")]

# Rows of the table: (tag, label in that eval CSV, model, variant). Seeds feed seed_levels only.
RUNS = [("baseline", m, m, "single view") for m in ("tripo", "meshy", "trellis2", "hunyuan3d")] + [
    ("multiview", "tripo_mv", "tripo", "multi-view input"),
    ("multiview", "meshy_mv", "meshy", "multi-view input"),
    ("settings", "hunyuan3d_norembg", "hunyuan3d", "no background removal"),
] + [("cleaned", m, m, "cleaned input") for m in ("tripo", "meshy", "trellis2", "hunyuan3d")]
RUNS_PASS2_VARIANTS = [  # Step 2.2 variants: four input views; the cluttered scenes with the clutter removed;
    # the encoding grid rendered flat (lighting off, same camera and GT)
    ("multiview", "tripo_mv", "tripo", "multi-view input"),
    ("multiview", "meshy_mv", "meshy", "multi-view input"),
    ("noclutter", "tripo_noclutter", "tripo", "clutter removed"),
    ("noclutter", "meshy_noclutter", "meshy", "clutter removed"),
    ("flat", "tripo_flat", "tripo", "flat shading"),
    ("flat", "meshy_flat", "meshy", "flat shading"),
]
SEED_LABELS = {
    "tripo": ["tripo_s43", "tripo_s44"],
    "meshy": ["meshy_r2", "meshy_r3"],
    "trellis2": ["trellis2_s43", "trellis2_s44"],
    "hunyuan3d": ["hunyuan3d_s43", "hunyuan3d_s44"],
}
VARIANT_SEED_LABELS = {  # a variant's seed 43/44 runs, kept in that variant's own eval CSV (same tag)
    "tripo_flat": ["tripo_flat_s43", "tripo_flat_s44"],
}
NOVEL = ["angle_45", "side_90", "back_180", "top"]
UNSEEN_IN_MV = ["angle_45", "top"]  # side_90 and back_180 were inputs in multi-view mode

PASS_MARGIN = 0.05
SPEED_BROKEN_FRONT, SPEED_MIN_COVERAGE = 0.60, 0.5
RELIEF_THICKNESS = 0.35
KEEP_PASS, KEEP_BROKEN, SHATTER_X, BLOAT_BROKEN = (0.75, 1.5), 0.25, 3.0, 1.3

# Failure modes seen in Steps 1.3/1.3b -> the tasks they break (rendered into the markdown)
FAILURE_MODES = [
    ("Flattened into a relief", "Meshy arrows (every run, also with 4 input views), TRELLIS.2 arrows (2 of 3 seeds), Meshy/TRELLIS.2/Hunyuan3D real figures",
     "Depth check broken; CP detection/classification, advection, swirl readable from the front only; speed order collapses in rotated views"),
    ("Depth guessed wrong (helix handedness, glyph depths)", "Hunyuan3D vortex (front depth order 0.27 = reversed), every single-view vortex (rotated-view depth order ~0.55 vs 0.78 for a 10 deg-off perfect copy)",
     "Depth check degraded/broken; swirl sense reversed; advection paths in depth unreliable"),
    ("Tubes fused (welded or thickened)", "Stent: Tripo 2, Meshy 1, Hunyuan3D 1 of 20 pieces (Hunyuan3D also bloated 1.4x); Meshy vortex 6 of 14",
     "Advection degraded (welded) or broken (bloated bundle); swirl harder to see"),
    ("Shattered into fragments", "TRELLIS.2 (vortex 1.9k fragments, cleaned real figures 113-215 pieces)",
     "Advection degraded: a curve breaks before reaching B"),
    ("Figure clutter rebuilt as geometry (box, cube, wall panels)", "2010 bounding box -> Tripo box shell / Meshy blank box; 2009 walls -> TRELLIS.2 textured cube; fixed for Tripo, Meshy, TRELLIS.2 by cleaning",
     "Every task broken (blank box, cube) or occluded from some views (box shell)"),
    ("Glyphs erased by background removal", "Hunyuan3D arrows, all 3 seeds (fixed by check_box_rembg=False)",
     "Every task broken"),
    ("Arrow heads garbled or ambiguous", "TRELLIS.2 arrows (rings, knobs, double cones); Tripo arrows next to the sink (starburst)",
     "CP classification and advection direction unreadable"),
    ("Colour encoding changed", "Tripo darkens textures; TRELLIS.2 shifts hues; Hunyuan3D 2009 loses the highlighted pathlines' colour",
     "Speed comparison degraded; highlighted curves cannot be singled out"),
]

# Failure modes the Pass 2 cases add (Step 2.2; Tripo and Meshy so far)
FAILURE_MODES_PASS2 = [
    ("Glyph lattice flattened into one layer", "Cone glyphs, both models (thickness 0.12x Tripo, 0.04x Meshy; 343 cones on 7 layers in the GT)",
     "Depth check broken; advection and swirl readable from the front only"),
    ("Lines and tubes flattened into a relief", "Meshy dipole streamtubes (0.34x), saddle-node lines (0.04x) and Lorenz (0.03x); Tripo Lorenz (0.34x). Tripo kept the dipole's and the saddle-node lines' depth (0.83x, 1.00x)",
     "Depth check broken; CP tasks, advection and swirl readable from the front only"),
    ("Paper clutter rebuilt as solids", "Tripo, cluttered saddle-node lines: frame, lens-shaped colour bar, panel label (bloat 1.96x); the lines shrink and flatten (0.34x vs 1.00x from the clean input). Not on the cluttered swirl vortex; Meshy ignored both",
     "Every task drops to front-only; the colour bar hides the lines from the side; automatic pose fails"),
    ("Hidden side of a surface torn", "Tripo stream surface (slots and holes behind, bottom capped)",
     "Advection across the far side breaks"),
    ("Critical-point colours mixed off the front", "Meshy dipole streamtubes (pole spheres half orange, half blue)",
     "CP classification by colour unreliable from rotated views"),
]


def _calibration(path: Path) -> pd.DataFrame:
    cal = pd.read_csv(path)
    cal["ref"] = cal["reference"].str.replace(r"pose_error_10deg_.*", "pose_error_10deg", regex=True)
    return cal


def _mean(row: pd.Series | pd.DataFrame, kind: str, views: list[str]):
    return row[[f"{kind}_acc_{v}" for v in views]].mean(axis=1 if isinstance(row, pd.DataFrame) else 0)


def probe_refs(cal: pd.DataFrame, case_id: str, novel: list[str]) -> dict:
    c = cal[cal["case_id"] == case_id]
    pose, relief, mirror = (c[c["ref"] == r] for r in ("pose_error_10deg", "relief_10pct", "depth_mirror"))
    return {
        "speed_front": float(pose["speed_acc_front_0"].mean()),
        "speed_novel": float(_mean(pose, "speed", novel).mean()),
        "depth_front": float(pose["depth_acc_front_0"].mean()),
        "depth_front_min": float(pose["depth_acc_front_0"].min()),
        "depth_front_mirror": float(mirror["depth_acc_front_0"].mean()),
        "depth_novel": float(_mean(pose, "depth", novel).mean()),
        "depth_novel_relief": float(_mean(relief, "depth", novel).mean()),
    }


def speed_level(p: pd.Series, ref: dict, novel: list[str]) -> tuple[str, str]:
    f, n, cov = float(p["speed_acc_front_0"]), float(_mean(p, "speed", novel)), float(p["speed_coverage_front_0"])
    pf, pn = ref["speed_front"] - PASS_MARGIN, ref["speed_novel"] - PASS_MARGIN
    ev = (f"speed order front {f:.2f}, rotated {n:.2f} (pass >= {pf:.2f}/{pn:.2f}); "
          f"coloured regions kept {cov:.0%}")
    if f < SPEED_BROKEN_FRONT or cov < SPEED_MIN_COVERAGE:
        return "broken", ev
    return ("pass" if f >= pf and n >= pn else "degraded"), ev


def depth_level(p: pd.Series, ref: dict, novel: list[str], thickness: float) -> tuple[str, str]:
    f, n = float(p["depth_acc_front_0"]), float(_mean(p, "depth", novel))
    pf, pn = ref["depth_front"] - PASS_MARGIN, ref["depth_novel"] - PASS_MARGIN
    # Reversed = below every 10 deg-off copy and nearer the depth mirror than them (refined Dec 8, after Pass 2)
    rev = min(ref["depth_front_min"] - PASS_MARGIN, (ref["depth_front_min"] + ref["depth_front_mirror"]) / 2)
    flat = ref["depth_novel_relief"] + PASS_MARGIN
    ev = (f"depth order front {f:.2f}, rotated {n:.2f} (pass >= {pf:.2f}/{pn:.2f}; reversed < {rev:.2f}; "
          f"relief-flat <= {flat:.2f}); thickness {thickness:.2f}x GT")
    if f < rev or n <= flat or thickness < RELIEF_THICKNESS:
        return "broken", ev
    return ("pass" if f >= pf and n >= pn else "degraded"), ev


def advection_level(e: pd.Series) -> tuple[str, str]:
    keep = float(e["n_components_0p1pct"]) / float(e["gt_n_components_0p1pct"])
    total_x = float(e["n_components"]) / float(e["gt_n_components"])
    bloat = float(e["relative_bloat_surface"])
    ev = (f"{int(e['n_components_0p1pct'])} pieces vs {int(e['gt_n_components_0p1pct'])} GT tubes "
          f"({keep:.0%}); {int(e['n_components'])} pieces incl. fragments; bloat {bloat:.2f}x")
    if keep <= KEEP_BROKEN and bloat >= BLOAT_BROKEN:
        return "broken", ev
    if KEEP_PASS[0] <= keep <= KEEP_PASS[1] and total_x <= SHATTER_X:
        return "pass", ev
    return "degraded", ev


def score_measured(task: str, basis: str, e: pd.Series, p: pd.Series | None, ref: dict | None, novel: list[str]) -> tuple[str, str]:
    if basis == "measured":
        return advection_level(e)
    if p is None:
        return "not run", "no probe result"
    if task == "speed":
        return speed_level(p, ref, novel)
    return depth_level(p, ref, novel, float(e["thickness_vs_gt"]))


def main(case_set: str = "pilot") -> None:
    full = case_set == "full"
    suffix = "_full" if full else ""
    evals = {t: pd.read_csv(p) for t, p in (FULL_EVAL_CSVS if full else EVAL_CSVS).items() if p.exists()}
    probes = pd.read_csv(RESULTS / f"task_probes{suffix}.csv")
    if full:  # the pilot cases' seed brackets reuse the pilot seed runs and their probes
        pilot = pd.read_csv(RESULTS / "task_probes.csv")
        probes = pd.concat([probes, pilot[pilot["tag"] == "seeds"]], ignore_index=True)
    cal = _calibration(RESULTS / f"task_probes_calibration{suffix}.csv")
    judg = yaml.safe_load(JUDGMENTS.read_text(encoding="utf-8")) or {}
    pool = benchmark_cases() if full else PILOT_FIVE
    cases = {c.case_id: c for c in pool}
    case_basis = BASIS
    runs = RUNS
    if full:
        known = {**BASIS, **BASIS_PASS2}
        case_basis = {c.case_id: known[c.case_id] for c in pool if c.case_id in known}
        present = list(dict.fromkeys(evals["baseline"]["model"]))
        runs = [("baseline", m, m, "single view") for m in [m for m in MODELS if m in present] + [m for m in present if m not in MODELS]]
        runs += [r for r in RUNS_PASS2_VARIANTS if r[0] in evals and r[1] in set(evals[r[0]]["model"])]
        missing = sorted(set(evals["baseline"]["case_id"]) - set(case_basis))
        if missing:
            print(f"WARNING: evaluated cases with no task basis, skipped: {', '.join(missing)}")

    def eval_row(tag: str, label: str, case_id: str) -> pd.Series | None:
        df = evals.get(tag)
        if df is None:
            return None
        hit = df[(df["model"] == label) & (df["case_id"] == case_id)]
        return None if hit.empty else hit.iloc[0]

    def probe_row(tag: str, label: str, case_id: str) -> pd.Series | None:
        hit = probes[(probes["tag"] == tag) & (probes["label"] == label) & (probes["case_id"] == case_id)]
        return None if hit.empty else hit.iloc[0]

    rows = []
    for tag, label, model, variant in runs:
        for case_id, tasks in case_basis.items():
            e = eval_row(tag, label, case_id)
            if e is None:
                continue
            kind = cases[case_id].kind
            novel = UNSEEN_IN_MV if tag == "multiview" else NOVEL
            ref = probe_refs(cal, case_id, novel) if kind == "synthetic" else None
            relief = kind == "synthetic" and float(e["thickness_vs_gt"]) < RELIEF_THICKNESS
            for task, basis in tasks.items():
                seed_levels = ""
                if basis.startswith("n/a"):
                    level, evidence, reason, used = "n/a", "", basis[5:], "n/a"
                elif basis in ("probe", "measured"):
                    level, evidence = score_measured(task, basis, e, probe_row(tag, label, case_id), ref, novel)
                    reason, used = "", basis
                    j = judg.get(f"{tag}/{label}/{case_id}/{task}")
                    if j:  # a visual check overrules the measurement, with its reason
                        level, reason, used = j["level"], j["reason"], f"{basis} + visual override"
                    if tag == "baseline" and not j:  # no seed bracket on a visually overruled cell
                        lv = [level]
                        for s in SEED_LABELS.get(model, []):
                            es = eval_row("seeds", s, case_id)
                            if es is not None:
                                lv.append(score_measured(task, basis, es, probe_row("seeds", s, case_id), ref, novel)[0])
                        seed_levels = "/".join(lv)
                    elif not j and any(eval_row(tag, s, case_id) is not None for s in VARIANT_SEED_LABELS.get(label, [])):
                        lv = [level]
                        for s in VARIANT_SEED_LABELS[label]:
                            es = eval_row(tag, s, case_id)
                            if es is not None:
                                lv.append(score_measured(task, basis, es, probe_row(tag, s, case_id), ref, novel)[0])
                        seed_levels = "/".join(lv)
                else:
                    j = judg.get(f"{tag}/{label}/{case_id}/{task}")
                    if j is None:
                        level, evidence, reason, used = "not judged", "", "", "visual"
                    else:
                        level, evidence, reason, used = j["level"], "", j["reason"], "visual"
                        if relief and level == "pass":
                            level, reason = "degraded", reason + " [capped: relief, front view only]"
                rows.append({
                    "case_id": case_id, "kind": kind, "tag": tag, "label": label, "model": model, "variant": variant,
                    "task": task, "level": level, "basis": used, "evidence": evidence, "reason": reason,
                    "seed_levels": seed_levels,
                })
    out = pd.DataFrame(rows)
    csv, md = RESULTS / f"figure_task_matrix{suffix}.csv", RESULTS / f"figure_task_matrix{suffix}.md"
    out.to_csv(csv, index=False)
    md.write_text(render_markdown(out, case_set), encoding="utf-8")
    print(f"Wrote {csv} ({len(out)} cells) and {md}")


LEVEL_TXT = {"pass": "Pass", "degraded": "Degraded", "broken": "**Broken**", "n/a": "n/a", "not judged": "–", "not run": "–"}
MODELS = ["tripo", "meshy", "trellis2", "hunyuan3d"]
MODEL_TXT = {"tripo": "Tripo v3", "meshy": "Meshy 7.5", "trellis2": "TRELLIS.2", "hunyuan3d": "Hunyuan3D-2.1"}


def _cell(r: pd.Series) -> str:
    txt = LEVEL_TXT[r["level"]]
    if r["seed_levels"] and len(set(r["seed_levels"].split("/"))) > 1:
        txt += f" ({r['seed_levels'].replace('degraded', 'D').replace('broken', 'B').replace('pass', 'P')})"
    return txt


def _cell_or_dash(t: pd.DataFrame, model: str) -> str:
    hit = t[t["model"] == model]
    return "–" if hit.empty else _cell(hit.iloc[0])


def _pdb(sub: pd.DataFrame) -> tuple[int, int, int]:
    v = sub[sub["level"].isin(["pass", "degraded", "broken"])]["level"].value_counts()
    return v.get("pass", 0), v.get("degraded", 0), v.get("broken", 0)


SCORED = ("pass", "degraded", "broken")


def _paired(var: pd.DataFrame, ref: pd.DataFrame, ref_case: dict[str, str] | None = None) -> pd.DataFrame:
    """Variant cells next to the reference run's level for the same model and task (both scored)."""
    v = var[var["level"].isin(SCORED)].copy()
    v["ref_case"] = v["case_id"].map(ref_case) if ref_case else v["case_id"]
    r = ref[ref["level"].isin(SCORED)][["case_id", "model", "task", "level"]].rename(
        columns={"case_id": "ref_case", "level": "ref_level"})
    return v.merge(r, on=["ref_case", "model", "task"])


def _pdb_txt(levels: pd.Series) -> str:
    return "/".join(str(int((levels == lv).sum())) for lv in SCORED)


def _changed(pairs: pd.DataFrame, ref_name: str, var_name: str) -> list[str]:
    out = [f"| Model | Case | Task | {ref_name} | {var_name} | {var_name} evidence / reason |", "|---|---|---|---|---|---|"]
    ch = pairs[pairs["level"] != pairs["ref_level"]]
    for _, r in ch.iterrows():
        out.append(f"| {MODEL_TXT.get(r['model'], r['model'])} | {r['case_id']} | {SHORT[r['task']]} | "
                   f"{LEVEL_TXT[r['ref_level']]} | {LEVEL_TXT[r['level']]} | {r['evidence'] or r['reason']} |")
    return out + ["", f"_Only cells whose level changed are listed; {len(pairs) - len(ch)} other compared cells are "
                      "unchanged._", ""]


def _variant_sections(df: pd.DataFrame, base: pd.DataFrame, models: list[str]) -> list[str]:
    md: list[str] = []
    mv = df[df["tag"] == "multiview"]
    if not mv.empty:
        md += ["## Four input views instead of one", "",
               "Input: front/left/back/right renders of the GT (Tripo gets left and right swapped, the way its API reads "
               "them). Rotated views are scored only on angle_45 and top, because the side and back were inputs. Counts are "
               "Pass/Degraded/Broken over the cells scored in both runs; visual cells count only where a multi-view run "
               "was judged (`configs/task_judgments.yaml`).", "",
               "| Model | Scenes | Cells | One image P/D/B | Four views P/D/B | Depth Pass, one image → four views |",
               "|---|---|---|---|---|---|"]
        pairs_all = []
        for m in models:
            pairs = _paired(mv[mv["model"] == m], base)
            if pairs.empty:
                continue
            pairs_all.append(pairs)
            d = pairs[pairs["task"] == "depth_occlusion"]
            md.append(f"| {MODEL_TXT.get(m, m)} | {pairs['case_id'].nunique()} | {len(pairs)} | "
                      f"{_pdb_txt(pairs['ref_level'])} | {_pdb_txt(pairs['level'])} | "
                      f"{int((d['ref_level'] == 'pass').sum())} → {int((d['level'] == 'pass').sum())} of {len(d)} |")
        md += [""] + _changed(pd.concat(pairs_all, ignore_index=True), "One image", "Four views")
    nc = df[df["tag"] == "noclutter"]
    if not nc.empty:
        base_of = dict((cl, cn) for cn, cl in CLUTTER_PAIRS)
        md += ["## Clutter removed from the cluttered inputs (oracle cleaning)", "",
               "The cluttered scenes re-run on the same render with the box, axes, colour bar and label left out. The "
               "camera stays pulled back as in the cluttered figure, so the field is smaller in the frame than in the clean "
               "base input. Counts are over cells scored in all three runs.", "",
               "| Model | Case | Cells | Clean base input | Cluttered | Clutter removed |", "|---|---|---|---|---|---|"]
        pairs_all = []
        for m in models:
            for cl in dict.fromkeys(nc[nc["model"] == m]["case_id"]):
                v = nc[(nc["model"] == m) & (nc["case_id"] == cl)]
                p_clut = _paired(v, base)
                p_clean = _paired(v, base, base_of)
                keep = set(p_clut["task"]) & set(p_clean["task"])
                p_clut, p_clean = p_clut[p_clut["task"].isin(keep)], p_clean[p_clean["task"].isin(keep)]
                if p_clut.empty:
                    continue
                pairs_all.append(p_clut)
                md.append(f"| {MODEL_TXT.get(m, m)} | {cl} | {len(p_clut)} | {_pdb_txt(p_clean['ref_level'])} | "
                          f"{_pdb_txt(p_clut['ref_level'])} | {_pdb_txt(p_clut['level'])} |")
        if pairs_all:
            md += [""] + _changed(pd.concat(pairs_all, ignore_index=True), "Cluttered", "Clutter removed")
    return md


def _grid_section(df: pd.DataFrame, base: pd.DataFrame, models: list[str]) -> list[str]:
    """The encoding x shading grid (vector_fields.CUE_GRID): each cell lit (its baseline input) and flat."""
    flat = df[df["tag"] == "flat"]
    if not (set(base["case_id"]) | set(flat["case_id"])) & set(CUE_GRID.values()):
        return []
    evals = {t: pd.read_csv(FULL_EVAL_CSVS[t]) for t in ("baseline", "seeds", "flat") if FULL_EVAL_CSVS[t].exists()}

    def one_thick(tag: str, label: str, case_id: str) -> float | None:
        e = evals.get(tag)
        hit = None if e is None else e[(e["model"] == label) & (e["case_id"] == case_id)]
        return None if hit is None or hit.empty else float(hit.iloc[0]["thickness_vs_gt"])

    def thick(tag: str, label: str, case_id: str, seed_tag: str, seeds: list[str]) -> str:
        t = one_thick(tag, label, case_id)
        if t is None:
            return "–"
        more = [x for x in (one_thick(seed_tag, s, case_id) for s in seeds) if x is not None]
        return f"{t:.2f}x" + (f" ({', '.join(f'{x:.2f}' for x in more)})" if more else "")

    def summary(sub: pd.DataFrame) -> tuple[str, str]:
        if sub.empty:
            return "–", "–"
        d = sub[sub["task"] == "depth_occlusion"]
        return _pdb_txt(sub["level"]), (LEVEL_TXT[d.iloc[0]["level"]] if not d.empty else "–")

    md = ["## Encoding × shading grid", "",
          "Three fields, each drawn as thin lines (tubes of radius 0.008), tubes and glyphs "
          "(`vector_fields.CUE_GRID`); lines and tubes on one field follow the same traced curves. *Flat* is the same "
          "render with lighting off (`src/benchmark/render_shading_inputs.py`), scored against the same GT. Counts are "
          "Pass/Degraded/Broken over each run's applicable cells; – = not run yet. Thickness is seed 42 (Meshy run 1), "
          "with seeds 43 and 44 in brackets where they were run.", "",
          "| Field | Encoding | Case | Model | Lit P/D/B | Lit depth | Lit thickness | Flat P/D/B | Flat depth | Flat thickness |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for (field, enc), cid in CUE_GRID.items():
        for m in models:
            lit = base[(base["case_id"] == cid) & (base["model"] == m)]
            fl = flat[(flat["case_id"] == cid) & (flat["model"] == m)]
            if lit.empty and fl.empty:
                continue
            (lp, ld), (fp, fd) = summary(lit), summary(fl)
            md.append(f"| {field} | {enc} | {cid} | {MODEL_TXT.get(m, m)} | {lp} | {ld} | {thick('baseline', m, cid, 'seeds', SEED_LABELS.get(m, []))} | "
                      f"{fp} | {fd} | {thick('flat', f'{m}_flat', cid, 'flat', VARIANT_SEED_LABELS.get(f'{m}_flat', []))} |")
    if not flat.empty:
        pairs = _paired(flat, base)
        md += ["", "### Flat vs. lit, cells scored in both runs", "",
               "| Model | Cases | Cells | Lit P/D/B | Flat P/D/B | Depth Pass, lit → flat |", "|---|---|---|---|---|---|"]
        for m in models:
            pm = pairs[pairs["model"] == m]
            if pm.empty:
                continue
            d = pm[pm["task"] == "depth_occlusion"]
            md.append(f"| {MODEL_TXT.get(m, m)} | {pm['case_id'].nunique()} | {len(pm)} | {_pdb_txt(pm['ref_level'])} | "
                      f"{_pdb_txt(pm['level'])} | {int((d['ref_level'] == 'pass').sum())} → {int((d['level'] == 'pass').sum())} "
                      f"of {len(d)} |")
        md += [""] + _changed(pairs, "Lit", "Flat")
    return md + [""]


def render_markdown(df: pd.DataFrame, case_set: str = "pilot") -> str:
    full = case_set == "full"
    suffix = "_full" if full else ""
    base = df[df["tag"] == "baseline"]
    models = MODELS + [m for m in dict.fromkeys(df["model"]) if m not in MODELS]  # a dropped-in model gets a column
    md = [
        f"# Step 2.2 viewer-task preservation (benchmark: {base[base['kind'] == 'synthetic']['case_id'].nunique()} synthetic cases + {base[base['kind'] == 'real']['case_id'].nunique()} real figures)" if full
        else "# Step 1.4 viewer-task preservation (pilot)",
        "",
        "Tasks: Forsberg, Chen & Laidlaw, *Comparing 3D Vector Field Visualization Methods: A User Study*, "
        "IEEE TVCG 15(6), 2009, plus a separate 3D depth/occlusion check. Generated by `src/tasks/taxonomy.py"
        + (" --set full" if full else "") + "` (rubric and thresholds in its docstring; visual judgments with reasons "
        f"in `configs/task_judgments.yaml`; per-cell evidence in `results/figure_task_matrix{suffix}.csv`).",
        "",
        "**Pass** = answerable from rotated 3D views; **Degraded** = partly (e.g. front view only); "
        "**Broken** = unanswerable or misleading. Speed and depth on synthetic cases are measured by asking "
        "\"is A faster/closer than B?\" for many point pairs against the GT (`src/tasks/task_probes.py`); advection "
        "on tube and line scenes from piece counts; the rest is judged visually. Real figures have no ground truth, so their "
        "levels judge readability only.",
        "",
    ]
    if full:
        md += ["Single-view runs (seed 42; Meshy run 1). TRELLIS.2 and Hunyuan3D have run only the 5 pilot cases so far; "
               "– marks a model not run on a case. A bracket lists a measured cell's level on all three runs (P/D/B, "
               "seed 42 first) where they disagree; only the pilot cases have seed runs.", ""]
    else:
        md += ["Single-view baseline (seed 42; Meshy run 1). A bracket lists a measured cell's level on all three runs "
               "(P/D/B, seed 42 first) where they disagree.", ""]
    for case_id in dict.fromkeys(base["case_id"]):
        sub = base[base["case_id"] == case_id]
        md += [f"### {case_id}", "", "| Task | " + " | ".join(MODEL_TXT.get(m, m) for m in models) + " |", "|---|" + "---|" * len(models)]
        for task in TASKS:
            t = sub[sub["task"] == task]
            if (t["level"] == "n/a").all():
                md.append(f"| {SHORT[task]} | n/a: " + t.iloc[0]["reason"] + " |" + " |" * (len(models) - 1))
                continue
            md.append(f"| {SHORT[task]} | " + " | ".join(_cell_or_dash(t, m) for m in models) + " |")
        md.append("")

    def totals(sel: pd.DataFrame, heading: str) -> list[str]:
        out = [f"### {heading}", "", "| Model | Cases | Pass | Degraded | Broken |", "|---|---|---|---|---|"]
        for m in models:
            s = sel[sel["model"] == m]
            if s.empty:
                continue
            p_, d_, b_ = _pdb(s)
            out.append(f"| {MODEL_TXT.get(m, m)} | {s['case_id'].nunique()} | {p_} | {d_} | {b_} |")
        return out + [""]

    if full:
        md += totals(base, "Totals over applicable cells (every case each model ran)")
        p2 = base[base["case_id"].isin(BASIS_PASS2)]
        ran = [set(p2[p2["model"] == m]["case_id"]) for m in dict.fromkeys(p2["model"])]
        common = set.intersection(*ran) if ran else set()
        who = " and ".join(MODEL_TXT.get(m, m) for m in dict.fromkeys(p2["model"]))
        md += totals(p2[p2["case_id"].isin(common)], f"Totals over the {len(common)} Pass 2 synthetic cases run by {who}")
    else:
        md += totals(base, "Totals over applicable cells (single-view baseline)")

    if not full:
        md += ["## What changes the outcome (Step 1.3b variants vs. the same model's single-view baseline)", "",
               "Multi-view rows score rotated views only on angle_45 and top (side and back were inputs). Visual tasks were "
               "re-judged only for the two arrow fixes (multi-view Tripo; Hunyuan3D without background removal).", "",
               "| Variant | Case | Task | Baseline | Variant | Variant evidence / reason |", "|---|---|---|---|---|---|"]
        var = df[df["tag"] != "baseline"]
        for _, r in var.iterrows():
            if r["level"] in ("n/a", "not judged", "not run"):
                continue
            b = base[(base["model"] == r["model"]) & (base["case_id"] == r["case_id"]) & (base["task"] == r["task"])]
            bl = LEVEL_TXT[b.iloc[0]["level"]] if not b.empty else "–"
            if bl == LEVEL_TXT[r["level"]]:
                continue
            md.append(f"| {MODEL_TXT.get(r['model'], r['model'])}, {r['variant']} | {r['case_id']} | {SHORT[r['task']]} | {bl} | "
                      f"{LEVEL_TXT[r['level']]} | {r['evidence'] or r['reason']} |")
        md += ["", "_Only cells whose level changed are listed._", ""]

    if full:
        md += ["## Same field, different encoding", "",
               "Each pair draws one field in the same pose two ways. Counts are Pass / Degraded / Broken over each case's "
               "applicable tasks; the depth column is the depth/occlusion check.", "",
               "| Field | Model | Encoding A | P/D/B | Depth | Encoding B | P/D/B | Depth |", "|---|---|---|---|---|---|---|---|"]
        for field, a, b in ENCODING_PAIRS:
            for m in models:
                sa, sb = base[(base["case_id"] == a) & (base["model"] == m)], base[(base["case_id"] == b) & (base["model"] == m)]
                if sa.empty or sb.empty:
                    continue
                da, db = (LEVEL_TXT[s[s["task"] == "depth_occlusion"].iloc[0]["level"]] for s in (sa, sb))
                md.append(f"| {field} | {MODEL_TXT.get(m, m)} | {a} | {'/'.join(map(str, _pdb(sa)))} | {da} | "
                          f"{b} | {'/'.join(map(str, _pdb(sb)))} | {db} |")
        md += ["", "## Paper clutter (cluttered input vs. the same model's clean input)", "",
               "The cluttered inputs add a bounding box or frame, axes, a colour bar and a panel label to the same render; "
               "the GT is unchanged.", "",
               "| Model | Case | Task | Clean | Cluttered | Cluttered evidence / reason |", "|---|---|---|---|---|---|"]
        same = 0
        for clean, cluttered in CLUTTER_PAIRS:
            for _, r in base[base["case_id"] == cluttered].iterrows():
                if r["level"] in ("n/a", "not judged", "not run"):
                    continue
                c = base[(base["case_id"] == clean) & (base["model"] == r["model"]) & (base["task"] == r["task"])]
                if c.empty:
                    continue
                if c.iloc[0]["level"] == r["level"]:
                    same += 1
                    continue
                md.append(f"| {MODEL_TXT.get(r['model'], r['model'])} | {cluttered} | {SHORT[r['task']]} | {LEVEL_TXT[c.iloc[0]['level']]} | "
                          f"{LEVEL_TXT[r['level']]} | {r['reason'] or r['evidence']} |")
        md += ["", f"_Only cells whose level changed are listed; {same} other applicable cells are unchanged._", ""]
        md += _variant_sections(df, base, models)
        md += _grid_section(df, base, models)

    md += ["## Failure modes (Steps 1.3/1.3b) → tasks they break", "", "| Failure mode | Where seen | Tasks affected |", "|---|---|---|"]
    md += [f"| {a} | {b} | {c} |" for a, b, c in FAILURE_MODES]
    if full:
        md += ["", "## Failure modes added by the Pass 2 cases (Step 2.2) → tasks they break", "",
               "| Failure mode | Where seen | Tasks affected |", "|---|---|---|"]
        md += [f"| {a} | {b} | {c} |" for a, b, c in FAILURE_MODES_PASS2]
    md += ["", "## Caveats", "",
           "* Probe accuracy depends on alignment; the pass bar is a perfect shape with a 10° pose error, so a "
           "reconstruction is never penalized for less error than that.",
           "* The stent's front view gives few clearly-different pairs (17 speed, 22 depth), so its probe cells are noisy "
           "(see the seed brackets).",
           "* Visual judgments are single-run and by one rater; real-figure judgments rate readability, not correctness.",
           "* The depth reversal cut was refined after the Pass 2 results (Dec 8): a front-view depth order below every "
           "10°-off copy now also has to sit closer to a depth-mirrored copy than to them. Three runs moved from Broken to "
           "Degraded: Tripo's spiral saddle (front 0.57 vs. mirror 0.23; rotated views pass at 0.79), Hunyuan3D without "
           "background removal on the arrows (front 0.47 vs. mirror 0.19) and TRELLIS.2 seed 43 on the vortex (front 0.57 "
           "vs. mirror 0.15; it only enters a seed bracket). Real reversals (e.g. Hunyuan3D's vortex, 0.27) are unchanged."]
    if full:
        md += ["* The depth probe cannot tell the cone-glyph lattice from its depth mirror (a mirrored copy keeps 0.93 "
               "front depth order), so depth on the cone glyphs is decided by thickness.",
               "* The same holds, less strongly, for the swirl-vortex arrows (mirror 0.52 vs. 0.45 for the worst 10°-off "
               "copy) and the Burgers tubes (0.62 vs. 0.53): a depth mirror is not flagged as reversed there. Flattening "
               "still is: a 10% relief scores at most 0.17 in rotated views on both, against at least 0.71 for a 10° pose error.",
               "* Tripo's mesh of the cluttered saddle-node lines is posed by hand (`configs/alignment_overrides.json`): the "
               "frame it built dominates voxel IoU, which laid the figure flat. Its speed and advection cells are visual "
               "overrides, because the probe and the piece count score the frame and colour bar, not the lines.",
               "* The Lorenz figure marks no critical point; its CP cells judge the two lobe centres (spiral foci), seen as "
               "the eyes of the loops."]
    md.append("")
    return "\n".join(md)


if __name__ == "__main__":
    np.seterr(all="ignore")
    ap = argparse.ArgumentParser(description="Score reconstructions on the viewer tasks.")
    ap.add_argument("--set", choices=["pilot", "full"], default="pilot",
                    help="pilot = the 5 Step 1.4 cases and the Step 1.3b variants; full = every benchmark case, single view")
    main(ap.parse_args().set)
