"""Step 1.4: Viewer-task preservation table (Pillar 2 pilot).

Scores every pilot reconstruction on the five user tasks of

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
            order below every 10 deg-perturbed copy) or as flat as a 10% relief in rotated views, or
            thickness < 0.35x GT; speed broken = front-view order < 0.60 or < 50% of the coloured
            regions kept.
  measured  advection on the tube scenes, from piece counts (src/eval/evaluate_3d.py): pass = 75-150%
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
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.reconstruct.pilot_cases import PILOT_FIVE

RESULTS = Path("results")
ABL = RESULTS / "ablations"
EVAL_CSVS = {
    "baseline": RESULTS / "3d_eval_metrics.csv",
    "seeds": ABL / "3d_eval_seeds.csv",
    "multiview": ABL / "3d_eval_multiview.csv",
    "settings": ABL / "3d_eval_settings.csv",
    "cleaned": ABL / "3d_eval_cleaned.csv",
}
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

# Rows of the table: (tag, label in that eval CSV, model, variant). Seeds feed seed_levels only.
RUNS = [("baseline", m, m, "single view") for m in ("tripo", "meshy", "trellis2", "hunyuan3d")] + [
    ("multiview", "tripo_mv", "tripo", "multi-view input"),
    ("multiview", "meshy_mv", "meshy", "multi-view input"),
    ("settings", "hunyuan3d_norembg", "hunyuan3d", "no background removal"),
] + [("cleaned", m, m, "cleaned input") for m in ("tripo", "meshy", "trellis2", "hunyuan3d")]
SEED_LABELS = {
    "tripo": ["tripo_s43", "tripo_s44"],
    "meshy": ["meshy_r2", "meshy_r3"],
    "trellis2": ["trellis2_s43", "trellis2_s44"],
    "hunyuan3d": ["hunyuan3d_s43", "hunyuan3d_s44"],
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
    ("Depth guessed wrong (helix handedness, glyph depths)", "Hunyuan3D vortex (front depth order 0.27 = reversed), TRELLIS.2 stent (one seed), every single-view vortex (rotated-view depth order ~0.55 vs 0.78 for a 10 deg-off perfect copy)",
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


def _calibration() -> pd.DataFrame:
    cal = pd.read_csv(RESULTS / "task_probes_calibration.csv")
    cal["ref"] = cal["reference"].str.replace(r"pose_error_10deg_.*", "pose_error_10deg", regex=True)
    return cal


def _mean(row: pd.Series | pd.DataFrame, kind: str, views: list[str]):
    return row[[f"{kind}_acc_{v}" for v in views]].mean(axis=1 if isinstance(row, pd.DataFrame) else 0)


def probe_refs(cal: pd.DataFrame, case_id: str, novel: list[str]) -> dict:
    c = cal[cal["case_id"] == case_id]
    pose, relief = c[c["ref"] == "pose_error_10deg"], c[c["ref"] == "relief_10pct"]
    return {
        "speed_front": float(pose["speed_acc_front_0"].mean()),
        "speed_novel": float(_mean(pose, "speed", novel).mean()),
        "depth_front": float(pose["depth_acc_front_0"].mean()),
        "depth_front_min": float(pose["depth_acc_front_0"].min()),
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
    rev, flat = ref["depth_front_min"] - PASS_MARGIN, ref["depth_novel_relief"] + PASS_MARGIN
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


def main() -> None:
    evals = {t: pd.read_csv(p) for t, p in EVAL_CSVS.items() if p.exists()}
    probes = pd.read_csv(RESULTS / "task_probes.csv")
    cal = _calibration()
    judg = yaml.safe_load(JUDGMENTS.read_text(encoding="utf-8")) or {}
    cases = {c.case_id: c for c in PILOT_FIVE}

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
    for tag, label, model, variant in RUNS:
        for case_id, tasks in BASIS.items():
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
                        for s in SEED_LABELS[model]:
                            es = eval_row("seeds", s, case_id)
                            if es is not None:
                                lv.append(score_measured(task, basis, es, probe_row("seeds", s, case_id), ref, novel)[0])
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
    out.to_csv(RESULTS / "figure_task_matrix.csv", index=False)
    (RESULTS / "figure_task_matrix.md").write_text(render_markdown(out), encoding="utf-8")
    print(f"Wrote {RESULTS / 'figure_task_matrix.csv'} ({len(out)} cells) and {RESULTS / 'figure_task_matrix.md'}")


LEVEL_TXT = {"pass": "Pass", "degraded": "Degraded", "broken": "**Broken**", "n/a": "n/a", "not judged": "–", "not run": "–"}
MODELS = ["tripo", "meshy", "trellis2", "hunyuan3d"]
MODEL_TXT = {"tripo": "Tripo v3", "meshy": "Meshy 7.5", "trellis2": "TRELLIS.2", "hunyuan3d": "Hunyuan3D-2.1"}


def _cell(r: pd.Series) -> str:
    txt = LEVEL_TXT[r["level"]]
    if r["seed_levels"] and len(set(r["seed_levels"].split("/"))) > 1:
        txt += f" ({r['seed_levels'].replace('degraded', 'D').replace('broken', 'B').replace('pass', 'P')})"
    return txt


def render_markdown(df: pd.DataFrame) -> str:
    md = [
        "# Step 1.4 viewer-task preservation (pilot)",
        "",
        "Tasks: Forsberg, Chen & Laidlaw, *Comparing 3D Vector Field Visualization Methods: A User Study*, "
        "IEEE TVCG 15(6), 2009, plus a separate 3D depth/occlusion check. Generated by `src/tasks/taxonomy.py` "
        "(rubric and thresholds in its docstring; visual judgments with reasons in `configs/task_judgments.yaml`; "
        "per-cell evidence in `results/figure_task_matrix.csv`).",
        "",
        "**Pass** = answerable from rotated 3D views; **Degraded** = partly (e.g. front view only); "
        "**Broken** = unanswerable or misleading. Speed and depth on synthetic cases are measured by asking "
        "\"is A faster/closer than B?\" for many point pairs against the GT (`src/tasks/task_probes.py`); advection "
        "on tube scenes from piece counts; the rest is judged visually. Real figures have no ground truth, so their "
        "levels judge readability only.",
        "",
        "Single-view baseline (seed 42; Meshy run 1). A bracket lists a measured cell's level on all three runs "
        "(P/D/B, seed 42 first) where they disagree.",
        "",
    ]
    base = df[df["tag"] == "baseline"]
    for case_id in BASIS:
        sub = base[base["case_id"] == case_id]
        md += [f"### {case_id}", "", "| Task | " + " | ".join(MODEL_TXT[m] for m in MODELS) + " |", "|---|" + "---|" * len(MODELS)]
        for task in TASKS:
            t = sub[sub["task"] == task]
            if (t["level"] == "n/a").all():
                md.append(f"| {SHORT[task]} | n/a: " + t.iloc[0]["reason"] + " |" + " |" * (len(MODELS) - 1))
                continue
            md.append(f"| {SHORT[task]} | " + " | ".join(_cell(t[t["model"] == m].iloc[0]) for m in MODELS) + " |")
        md.append("")

    md += ["### Totals over applicable cells (single-view baseline)", "", "| Model | Pass | Degraded | Broken |", "|---|---|---|---|"]
    for m in MODELS:
        v = base[(base["model"] == m) & base["level"].isin(["pass", "degraded", "broken"])]["level"].value_counts()
        md.append(f"| {MODEL_TXT[m]} | {v.get('pass', 0)} | {v.get('degraded', 0)} | {v.get('broken', 0)} |")
    md.append("")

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
        md.append(f"| {MODEL_TXT[r['model']]}, {r['variant']} | {r['case_id']} | {SHORT[r['task']]} | {bl} | "
                  f"{LEVEL_TXT[r['level']]} | {r['evidence'] or r['reason']} |")
    md += ["", "_Only cells whose level changed are listed._", ""]

    md += ["## Failure modes (Steps 1.3/1.3b) → tasks they break", "", "| Failure mode | Where seen | Tasks affected |", "|---|---|---|"]
    md += [f"| {a} | {b} | {c} |" for a, b, c in FAILURE_MODES]
    md += ["", "## Caveats", "",
           "* Probe accuracy depends on alignment; the pass bar is a perfect shape with a 10° pose error, so a "
           "reconstruction is never penalized for less error than that.",
           "* The stent's front view gives few clearly-different pairs (17 speed, 22 depth), so its probe cells are noisy "
           "(see the seed brackets).",
           "* Visual judgments are single-run and by one rater; real-figure judgments rate readability, not correctness.",
           ""]
    return "\n".join(md)


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
