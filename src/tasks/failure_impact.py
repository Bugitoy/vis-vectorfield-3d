"""Step 2.3: Failure-to-task impact heatmap (Pillar 2).

Which measured failure modes go with which viewer tasks, over every synthetic run in the Pass 2
task matrix (single view, four input views, clutter removed, flat shading). A run's failure modes
come from its measurements against the GT, using the task rubric's own thresholds
(src/tasks/taxonomy.py):

  relief       thickness < 0.35x GT
  fused        tube and line scenes (advection measured): < 75% of the GT's tubes kept as pieces
  shattered    > 3x the GT's pieces in total
  bloated      surface >= 1.3x GT
  reversed     front-view depth order below the depth check's reversal cut
  colour lost  < 50% of the coloured regions kept in the front view
  none         none of the above

A run can show several modes and counts in each. A cell gives the Pass/Degraded/Broken counts of
one task over the runs with that mode, coloured by mean severity (Pass 0, Degraded 0.5, Broken 1).
Cells marked with a dagger are set or capped by the rubric from the same measurement (a relief's
depth check is Broken by definition, and its visual tasks are capped at Degraded), so they restate
the rubric rather than report a finding. Real figures are left out: they have no GT to measure
failures against.

Writes results/failure_task_impact.{csv,md} and results/charts/failure_task_heatmap.png.

Usage:
    uv run python -m src.tasks.failure_impact
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

from src.eval import plot_comparisons as pc
from src.tasks import taxonomy as tx

MODES = {  # key -> (row label, tasks the rubric sets or caps from the same measurement)
    "relief": ("Relief: thickness < 0.35x GT",
               {"depth_occlusion", "critical_point_detection", "critical_point_classification", "swirl", "advection"}),
    "fused": ("Tubes fused: < 75% kept as pieces", {"advection"}),
    "shattered": ("Shattered: > 3x the GT's pieces", {"advection"}),
    "bloated": ("Bloated: surface ≥ 1.3x GT", {"advection"}),
    "reversed": ("Depth reversed (front view)", {"depth_occlusion"}),
    "colour_lost": ("Colour lost: < 50% of regions kept", {"speed"}),
    "none": ("None of these", set()),
}
SEVERITY = {"pass": 0.0, "degraded": 0.5, "broken": 1.0}
# Reference sequential ramp (blue, steps 100-700): light = near zero
RAMP = ["#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
        "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
DAGGER = "†"
COL_TXT = {"critical_point_detection": "CP\ndetection", "critical_point_classification": "CP\nclassification",
           "advection": "Advection", "swirl": "Swirl", "speed": "Speed\ncomparison", "depth_occlusion": "Depth /\nocclusion"}


def run_modes() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(scored synthetic cells of the Pass 2 matrix, one row per run with its failure modes)."""
    m = pd.read_csv(tx.RESULTS / "figure_task_matrix_full.csv", keep_default_na=False)
    m = m[(m["kind"] == "synthetic") & m["level"].isin(list(SEVERITY))]
    evals = {t: pd.read_csv(p) for t, p in tx.FULL_EVAL_CSVS.items() if p.exists()}
    probes = pd.read_csv(tx.RESULTS / "task_probes_full.csv")
    cal = tx._calibration(tx.RESULTS / "task_probes_calibration_full.csv")
    measured_adv = {c for c, b in {**tx.BASIS, **tx.BASIS_PASS2}.items() if b.get("advection") == "measured"}
    rows = []
    for r in m[["tag", "label", "model", "case_id"]].drop_duplicates().itertuples(index=False):
        e = evals[r.tag]
        e = e[(e["model"] == r.label) & (e["case_id"] == r.case_id)].iloc[0]
        p = probes[(probes["tag"] == r.tag) & (probes["label"] == r.label) & (probes["case_id"] == r.case_id)]
        p = None if p.empty else p.iloc[0]
        ref = tx.probe_refs(cal, r.case_id, tx.UNSEEN_IN_MV if r.tag == "multiview" else tx.NOVEL)
        rev_cut = min(ref["depth_front_min"] - tx.PASS_MARGIN, (ref["depth_front_min"] + ref["depth_front_mirror"]) / 2)
        keep = float(e["n_components_0p1pct"]) / float(e["gt_n_components_0p1pct"])
        modes = {
            "relief": float(e["thickness_vs_gt"]) < tx.RELIEF_THICKNESS,
            "fused": r.case_id in measured_adv and keep < tx.KEEP_PASS[0],
            "shattered": float(e["n_components"]) / float(e["gt_n_components"]) > tx.SHATTER_X,
            "bloated": float(e["relative_bloat_surface"]) >= tx.BLOAT_BROKEN,
            "reversed": p is not None and float(p["depth_acc_front_0"]) < rev_cut,
            "colour_lost": p is not None and float(p["speed_coverage_front_0"]) < tx.SPEED_MIN_COVERAGE,
        }
        modes["none"] = not any(modes.values())
        rows.append({**r._asdict(), **modes})
    return m, pd.DataFrame(rows)


def impact_table(cells: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    mm = cells.merge(runs, on=["tag", "label", "model", "case_id"])
    out = []
    for mode, (label, rubric) in MODES.items():
        sub = mm[mm[mode]]
        for task in tx.TASKS:
            lv = sub[sub["task"] == task]["level"]
            n = len(lv)
            out.append({
                "mode": mode, "mode_label": label, "runs_with_mode": int(runs[mode].sum()), "task": task,
                "cells": n, "pass": int((lv == "pass").sum()), "degraded": int((lv == "degraded").sum()),
                "broken": int((lv == "broken").sum()),
                "severity": round(float(lv.map(SEVERITY).mean()), 3) if n else float("nan"),
                "set_by_rubric": task in rubric,
            })
    return pd.DataFrame(out)


def render_markdown(tab: pd.DataFrame, runs: pd.DataFrame) -> str:
    tags = runs["tag"].value_counts()
    md = ["# Failure modes → viewer tasks (Step 2.3)", "",
          f"{len(runs)} synthetic runs from the Pass 2 task matrix (`results/figure_task_matrix_full.csv`): "
          + ", ".join(f"{n} {t}" for t, n in tags.items()) + ". Generated by `src/tasks/failure_impact.py` (definitions "
          "in its docstring; thresholds are the task rubric's). Each cell: Pass/Degraded/Broken counts of that task over "
          "the runs showing the failure, then mean severity (Pass 0, Degraded 0.5, Broken 1). A run can show several "
          f"failures. {DAGGER} = set or capped by the rubric from the same measurement, so it restates the rubric.", "",
          "| Failure mode | Runs | " + " | ".join(tx.SHORT[t] for t in tx.TASKS) + " |",
          "|---|---|" + "---|" * len(tx.TASKS)]
    for mode, (label, _) in MODES.items():
        t = tab[tab["mode"] == mode].set_index("task")
        cells = []
        for task in tx.TASKS:
            r = t.loc[task]
            cells.append("–" if r["cells"] == 0 else
                         f"{r['pass']}/{r['degraded']}/{r['broken']} ({r['severity']:.2f})" + (f" {DAGGER}" if r["set_by_rubric"] else ""))
        md.append(f"| {label} | {int(t['runs_with_mode'].iloc[0])} | " + " | ".join(cells) + " |")
    md += ["", "## Runs per failure mode", ""]
    for mode, (label, _) in MODES.items():
        sub = runs[runs[mode]]
        md.append(f"* **{label}** ({len(sub)}): " + (", ".join(f"{a} {b}" for a, b in zip(sub["label"], sub["case_id"])) or "none"))
    md += ["", "## Caveats", "",
           "* The modes are detected from the same measurements the rubric uses for advection, speed and depth, so those "
           f"links ({DAGGER}) hold by construction. The informative cells are the others: visual judgments (CP tasks, swirl, "
           "advection on glyph and surface scenes) and the speed probe, which no failure threshold sets.",
           "* Rows with few runs (shattered, reversed, colour lost) are anecdotes, not rates.",
           "* Failures the measurements cannot see are left out: clutter rebuilt as geometry, garbled arrow heads, a torn "
           "hidden side, mixed pole colours (see the failure-mode tables in `results/figure_task_matrix_full.md`).", ""]
    return "\n".join(md)


def plot(tab: pd.DataFrame) -> None:
    pc._style()
    modes, tasks = list(MODES), list(tx.TASKS)
    sev = np.array([[tab[(tab["mode"] == m) & (tab["task"] == t)]["severity"].iloc[0] for t in tasks] for m in modes])
    cmap = LinearSegmentedColormap.from_list("seq_blue", RAMP)
    fig = pc.plt.figure(figsize=(9.6, 6.4))
    top = pc._header(fig, "Which reconstruction failures break which viewer tasks",
                     "Synthetic runs of the Pass 2 benchmark (single view, four views, clutter removed, flat shading). "
                     "Each cell: Pass / Degraded / Broken counts of that task over the runs showing the failure; colour = "
                     f"mean severity. {DAGGER} = set or capped by the task rubric from the same measurement. A run can show "
                     "several failures.", axes_titles=True)
    ax = fig.add_axes([0.3, 0.2, 0.68, top - 0.24])
    for i, m in enumerate(modes):
        for j, t in enumerate(tasks):
            r = tab[(tab["mode"] == m) & (tab["task"] == t)].iloc[0]
            if r["cells"] == 0:
                ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor="#f4f4f4", edgecolor="#ffffff", linewidth=2))
                ax.text(j, i, "–", ha="center", va="center", color=pc.INK2, fontsize=10)
                continue
            s = float(r["severity"])
            ax.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=cmap(s), edgecolor="#ffffff", linewidth=2))
            ink = "#ffffff" if s > 0.6 else pc.INK
            txt = f"{r['pass']}/{r['degraded']}/{r['broken']}" + (f" {DAGGER}" if r["set_by_rubric"] else "")
            ax.text(j, i, txt, ha="center", va="center", color=ink, fontsize=9.5,
                    fontweight="normal" if r["set_by_rubric"] else "bold")
    ax.set_xlim(-0.5, len(tasks) - 0.5)
    ax.set_ylim(len(modes) - 0.5, -0.5)
    ax.xaxis.tick_top()
    ax.set_xticks(range(len(tasks)), [COL_TXT[t] for t in tasks], fontsize=9.5, color=pc.INK)
    runs_n = {m: int(tab[tab["mode"] == m]["runs_with_mode"].iloc[0]) for m in modes}
    ax.set_yticks(range(len(modes)), [f"{MODES[m][0]}  ({runs_n[m]} run{'s' if runs_n[m] != 1 else ''})" for m in modes], fontsize=9.5)
    for s in ax.spines.values():
        s.set_visible(False)
    cax = fig.add_axes([0.3, 0.09, 0.4, 0.025])
    cb = fig.colorbar(pc.plt.cm.ScalarMappable(cmap=cmap, norm=pc.plt.Normalize(0, 1)), cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1], labels=["all Pass", "all Degraded", "all Broken"])
    cb.outline.set_visible(False)
    cax.tick_params(labelsize=9, colors=pc.INK2)
    cax.set_title("mean severity", fontsize=9, color=pc.INK2, loc="left")
    pc._save(fig, "failure_task_heatmap.png")


def main() -> None:
    cells, runs = run_modes()
    tab = impact_table(cells, runs)
    tab.to_csv(tx.RESULTS / "failure_task_impact.csv", index=False)
    (tx.RESULTS / "failure_task_impact.md").write_text(render_markdown(tab, runs), encoding="utf-8")
    print(f"Wrote {tx.RESULTS / 'failure_task_impact.csv'} and .md ({len(runs)} runs)")
    plot(tab)


if __name__ == "__main__":
    main()
