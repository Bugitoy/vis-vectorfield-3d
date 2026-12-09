"""Step 2.2: Comparison charts for the README and the report (static PNGs in results/charts/).

  task_outcomes.png        Pass / Degraded / Broken per model, from the viewer-task matrix:
                           the 5 pilot cases (all four models) and the Pass 2 synthetic scenes
                           that every model shown has run (9 for Tripo and Meshy).
  thickness_by_scene.png   thickness vs. GT per synthetic scene and model (log scale), with the
                           relief band (< 0.35x) the task rubric treats as flattened.
  multiview_vs_single.png  single input image vs. four input views (front/left/back/right GT
                           renders), per scene: voxel IoU and thickness vs. GT.
  multiview_tasks.png      the same comparison in viewer-task outcomes (cells scored in both runs).
  cleaned_vs_raw.png       raw vs. cleaned real figures: front-view DINOv2 similarity to the image
                           each run saw, per model.

Colours follow the model (Tripo blue, Meshy orange, TRELLIS.2 aqua, Hunyuan3D yellow: the first
four slots of the dataviz reference palette, validated for colour-vision deficiency); task levels
use the status colours. Every series is also named in text, so nothing relies on colour alone.
results/figures/ is gitignored (it holds VIS30K figures), so the charts live in results/charts/.

Usage:
    uv run python -m src.eval.plot_comparisons
"""

from __future__ import annotations

import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

from src.reconstruct.pilot_cases import PILOT_FIVE, synthetic_cases  # noqa: E402

RESULTS = Path("results")
OUT = RESULTS / "charts"

MODELS = ["tripo", "meshy", "trellis2", "hunyuan3d"]
MODEL_TXT = {"tripo": "Tripo v3", "meshy": "Meshy 7.5", "trellis2": "TRELLIS.2", "hunyuan3d": "Hunyuan3D-2.1"}
MODEL_COLOR = {"tripo": "#257de0", "meshy": "#f47230", "trellis2": "#00b894", "hunyuan3d": "#f2a600"}
MODEL_MARKER = {"tripo": "o", "meshy": "D", "trellis2": "s", "hunyuan3d": "^"}
LEVEL_COLOR = {"pass": "#0aac23", "degraded": "#fbb315", "broken": "#dc3c3d"}
LEVEL_INK = {"pass": "#ffffff", "degraded": "#0b0b0b", "broken": "#ffffff"}
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RELIEF = 0.35

SCENE_TXT = {
    "syn_swirl_vortex": "Swirl vortex · tubes",
    "syn_curved_stent_flow": "Curved stent · tubes",
    "syn_arrow_glyphs": "Dipole · arrow glyphs",
    "syn_dipole_streamtubes": "Dipole · streamtubes",
    "syn_vortex_ribbons": "Swirl vortex · ribbons",
    "syn_stream_surface": "Burgers vortex · stream surface",
    "syn_vortex_cone_glyphs": "Burgers vortex · cone glyphs",
    "syn_saddle_node_lines": "Saddle + node · thin lines",
    "syn_spiral_saddle": "Spiral saddle · tubes",
    "syn_lorenz_tangle": "Lorenz · thin lines",
    "syn_swirl_vortex_clutter": "Swirl vortex · tubes, cluttered input",
    "syn_saddle_node_lines_clutter": "Saddle + node · lines, cluttered input",
    "syn_dipole_lines": "Dipole · thin lines",
    "syn_swirl_vortex_lines": "Swirl vortex · thin lines",
    "syn_swirl_vortex_arrows": "Swirl vortex · arrow glyphs",
    "syn_burgers_lines": "Burgers vortex · thin lines",
    "syn_burgers_tubes": "Burgers vortex · streamtubes",
    "real_streamlines_vis2010": "VIS 2010 streamlines",
    "real_flow_loops_vis2009": "VIS 2009 flow loops",
}


def _style() -> None:
    plt.rcParams.update({
        "font.family": ["Segoe UI", "DejaVu Sans"],
        "font.size": 10,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": INK2,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "xtick.minor.size": 0,
        "axes.grid": False,
        "figure.facecolor": "#ffffff",
        "axes.facecolor": "#ffffff",
        "savefig.facecolor": "#ffffff",
    })


def _xgrid(ax: plt.Axes) -> None:
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)


def _header(fig: plt.Figure, title: str, subtitle: str, handles: list | None = None,
            axes_titles: bool = True) -> float:
    """Title, wrapped subtitle and a legend row, laid out in inches from the top edge.

    Returns the figure fraction where the plots can start (room left for panel titles)."""
    h, w = fig.get_figheight(), fig.get_figwidth()
    lines = textwrap.wrap(subtitle, width=int(w / 0.072))
    y = 0.14
    fig.text(0.012, 1 - y / h, title, fontsize=13, fontweight="bold", color=INK, va="top")
    y += 0.31
    fig.text(0.012, 1 - y / h, "\n".join(lines), fontsize=9.5, color=INK2, va="top", linespacing=1.4)
    y += 0.19 * len(lines) + 0.1
    if handles:
        fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.006, 1 - y / h), ncol=len(handles),
                   frameon=False, fontsize=9.5, borderaxespad=0, handletextpad=0.4, columnspacing=1.8)
        y += 0.32
    return 1 - (y + (0.38 if axes_titles else 0.12)) / h


def _bottom(fig: plt.Figure, inches: float) -> float:
    return inches / fig.get_figheight()


def _hspace(fig: plt.Figure, top: float, bottom: float, n: int, gap_in: float = 1.05) -> float:
    """subplots_adjust hspace (a fraction of the mean panel height) for a fixed gap in inches."""
    if n < 2:
        return 0.2
    area = fig.get_figheight() * (top - bottom)
    return gap_in / ((area - (n - 1) * gap_in) / n)


def _save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print(f"Wrote {OUT / name}")


def _stacked(ax: plt.Axes, rows: list[tuple[str, pd.Series]], n_cells: int) -> None:
    """One Pass/Degraded/Broken bar per row (top row first), counts printed inside the segments."""
    rows = rows[::-1]
    for y, (_, levels) in enumerate(rows):
        counts = levels.value_counts()
        left = 0
        for level in LEVEL_COLOR:
            n = int(counts.get(level, 0))
            if n == 0:
                continue
            ax.barh(y, n, left=left, height=0.64, color=LEVEL_COLOR[level], edgecolor="#ffffff", linewidth=2)
            ax.text(left + n / 2, y, str(n), ha="center", va="center", fontsize=9.5, color=LEVEL_INK[level],
                    fontweight="bold")
            left += n
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.set_ylim(-0.55, len(rows) - 0.45)
    ax.set_xlim(0, n_cells)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_xlabel("task cells", fontsize=9)
    _xgrid(ax)


LEVEL_HANDLES = [Patch(color=LEVEL_COLOR[k], label=k.capitalize()) for k in LEVEL_COLOR]


# --------------------------------------------------------------------------------------------
def task_outcomes() -> None:
    m = pd.read_csv(RESULTS / "figure_task_matrix_full.csv", keep_default_na=False)
    m = m[(m["tag"] == "baseline") & m["level"].isin(list(LEVEL_COLOR))]
    pilot = {c.case_id for c in PILOT_FIVE}
    p2 = m[~m["case_id"].isin(pilot) & m["case_id"].str.startswith("syn_")]
    ran = [set(p2[p2["model"] == x]["case_id"]) for x in dict.fromkeys(p2["model"])]
    common = set.intersection(*ran) if ran else set()  # same scenes for every model shown
    groups = [("5 pilot cases (3 synthetic scenes, 2 real figures)", m[m["case_id"].isin(pilot)]),
              (f"{len(common)} Pass 2 synthetic scenes", p2[p2["case_id"].isin(common)])]
    groups = [(label, sub) for label, sub in groups if len(sub)]
    rows = [len(set(sub["model"])) for _, sub in groups]
    fig_h = 1.95 + 0.42 * sum(rows) + 1.05 * (len(groups) - 1) + 0.5
    fig, axes = plt.subplots(len(groups), 1, figsize=(8.6, fig_h), squeeze=False,
                             gridspec_kw={"height_ratios": rows})
    top = _header(fig, "Which viewer tasks survive single-image 3D reconstruction",
                  "Forsberg–Chen–Laidlaw tasks plus a depth check, one input image per run. Pass: answerable from "
                  "rotated views. Degraded: answerable from the front view only, or only in part. Broken: "
                  "unanswerable or misleading.", LEVEL_HANDLES)
    for ax, (label, sub) in zip(axes[:, 0], groups):
        n_cells = int(sub.groupby("model").size().max())
        _stacked(ax, [(MODEL_TXT[x], sub[sub["model"] == x]["level"]) for x in MODELS if x in set(sub["model"])],
                 n_cells)
        ax.set_title(f"{label}: {n_cells} applicable task cells per model", loc="left", fontsize=10,
                     fontweight="bold", color=INK)
    bottom = _bottom(fig, 0.5)
    fig.subplots_adjust(left=0.16, right=0.98, top=top, bottom=bottom, hspace=_hspace(fig, top, bottom, len(groups)))
    _save(fig, "task_outcomes.png")


# --------------------------------------------------------------------------------------------
def thickness_by_scene() -> None:
    e = pd.read_csv(RESULTS / "3d_eval_full.csv")
    scenes = [c.case_id for c in synthetic_cases() if c.case_id in set(e["case_id"])]
    models = [x for x in MODELS if x in set(e["model"])]
    vals = {(r.model, r.case_id): float(r.thickness_vs_gt) for r in e.itertuples() if pd.notna(r.thickness_vs_gt)}
    n_per_model = {m: sum(1 for (mm, _) in vals if mm == m) for m in models}
    fig_h = 1.7 + 0.5 * len(scenes) + 0.6
    fig, ax = plt.subplots(figsize=(8.6, fig_h))
    handles = [Line2D([], [], marker=MODEL_MARKER[m], linestyle="", color=MODEL_COLOR[m], markeredgecolor="#ffffff",
                      markersize=8.5, label=f"{MODEL_TXT[m]} ({n_per_model[m]} scenes)") for m in models]
    top = _header(fig, "Where single-image reconstructions go flat",
                  "Thickness of each reconstruction relative to its ground truth, one input image per scene. "
                  f"Below {RELIEF}x (shaded) the task rubric scores depth as broken. TRELLIS.2 and Hunyuan3D-2.1 "
                  "have only run the pilot scenes so far.", handles, axes_titles=False)
    ax.axvspan(0.01, RELIEF, color="#f4f4f4", zorder=0)
    ax.axvline(1.0, color=AXIS, linewidth=1.2, zorder=1)
    rows = scenes[::-1]
    ax.text(0.0215, -0.85, f"flattened (< {RELIEF}x GT)", fontsize=8.5, color=INK2, va="center")
    ax.text(1.0, -0.85, "  as thick as GT", fontsize=8.5, color=INK2, va="center")
    for y, case in enumerate(rows):
        present = [m for m in models if (m, case) in vals]
        spread = 0.085 * (len(present) - 1)
        for m, dy in zip(present, np.linspace(spread, -spread, len(present)) if present else []):
            ax.scatter([max(vals[(m, case)], 0.021)], [y + dy], s=60, marker=MODEL_MARKER[m], color=MODEL_COLOR[m],
                       edgecolor="#ffffff", linewidth=1.2, zorder=3)
    ax.set_xscale("log")
    ax.set_xlim(0.02, 2.0)
    ax.set_xticks([0.03, 0.1, 0.35, 1.0, 2.0], ["0.03x", "0.1x", "0.35x", "1x", "2x"])
    ax.set_yticks(range(len(rows)), [SCENE_TXT.get(c, c) for c in rows])
    ax.set_ylim(-1.3, len(rows) - 0.5)
    ax.set_xlabel("thickness vs. ground truth (shortest / longest principal extent, relative to the GT; log scale)",
                  fontsize=9)
    _xgrid(ax)
    fig.subplots_adjust(left=0.3, right=0.97, top=top, bottom=_bottom(fig, 0.6))
    _save(fig, "thickness_by_scene.png")


# --------------------------------------------------------------------------------------------
def _delta_txt(a: float, b: float, log: bool) -> str:
    return f"×{b / a:.1f}" if log else f"{round(b - a, 2) + 0.0:+.2f}"


def _dumbbell(ax: plt.Axes, rows: list[str], before: list[float], after: list[float], color: str, log: bool,
              fmt: str) -> None:
    for y, (a, b) in enumerate(zip(before, after)):
        if np.isnan(a) or np.isnan(b):
            continue
        ax.plot([a, b], [y, y], color=AXIS, linewidth=2, zorder=1, solid_capstyle="round")
        ax.scatter([a], [y], s=64, facecolor="#ffffff", edgecolor=color, linewidth=2, zorder=3)
        ax.scatter([b], [y], s=64, color=color, edgecolor="#ffffff", linewidth=1.2, zorder=4)
        x = max(a, b) * 1.13 if log else max(a, b) + 0.035
        ax.text(x, y, f"{fmt.format(b)}  ({_delta_txt(a, b, log)})", va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(rows)), rows)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    _xgrid(ax)


def _hollow_filled(hollow: str, filled: str) -> list[Line2D]:
    return [Line2D([], [], marker="o", linestyle="", markerfacecolor="#ffffff", markeredgecolor=INK2, markersize=8,
                   markeredgewidth=2, label=hollow),
            Line2D([], [], marker="o", linestyle="", color=INK2, markersize=8, label=filled)]


def multiview_vs_single() -> None:
    single = pd.read_csv(RESULTS / "3d_eval_full.csv")
    mv = pd.read_csv(RESULTS / "ablations" / "3d_eval_multiview.csv")
    order = [c.case_id for c in synthetic_cases()]
    panels = []
    for model in ("tripo", "meshy"):
        label = f"{model}_mv"
        cases = [c for c in order if c in set(mv[mv["model"] == label]["case_id"])
                 and c in set(single[single["model"] == model]["case_id"])][::-1]
        if cases:
            panels.append((model, label, cases))
    rows = [len(c) for _, _, c in panels]
    fig_h = 1.95 + 0.4 * sum(rows) + 1.05 * (len(panels) - 1) + 0.6
    fig, axes = plt.subplots(len(panels), 2, figsize=(10.5, fig_h), squeeze=False,
                             gridspec_kw={"height_ratios": rows, "wspace": 0.06})
    top = _header(fig, "Four input views instead of one",
                  "Input: front/left/back/right renders of the ground truth, so the side and back are inputs rather "
                  "than novel views. The value printed is for four views; the change is from one image.",
                  _hollow_filled("one input image", "four input views"))
    for r, (model, label, cases) in enumerate(panels):
        s = single[single["model"] == model].set_index("case_id")
        v = mv[mv["model"] == label].set_index("case_id")
        names = [SCENE_TXT.get(c, c) for c in cases]
        for col, (metric, log, fmt, xlabel) in enumerate([
            ("best_dilated_voxel_iou", False, "{:.2f}", "voxel IoU with the GT (dilated 32³; higher = closer shape)"),
            ("thickness_vs_gt", True, "{:.2f}x", "thickness vs. GT (log scale; 1x = as thick as GT)"),
        ]):
            ax = axes[r, col]
            _dumbbell(ax, names, [float(s.loc[c, metric]) for c in cases], [float(v.loc[c, metric]) for c in cases],
                      MODEL_COLOR[model], log, fmt)
            if log:
                ax.set_xscale("log")
                ax.set_xlim(0.02, 4.0)
                ax.set_xticks([0.03, 0.1, 0.35, 1.0, 2.0], ["0.03x", "0.1x", "0.35x", "1x", "2x"])
                ax.axvline(1.0, color=AXIS, linewidth=1.0, zorder=0)
                ax.set_yticklabels([])
            else:
                ax.set_xlim(0, 1.25)
                ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
            ax.set_xlabel(xlabel, fontsize=9)
            ax.set_title(f"{MODEL_TXT[model]}: {len(cases)} scenes" if col == 0 else "", loc="left", fontsize=10.5,
                         fontweight="bold")
    bottom = _bottom(fig, 0.6)
    fig.subplots_adjust(left=0.22, right=0.97, top=top, bottom=bottom, hspace=_hspace(fig, top, bottom, len(panels)))
    _save(fig, "multiview_vs_single.png")


def multiview_tasks() -> None:
    m = pd.read_csv(RESULTS / "figure_task_matrix_full.csv", keep_default_na=False)
    m = m[m["level"].isin(list(LEVEL_COLOR))]
    keys = ["case_id", "model", "task"]
    pairs = m[m["tag"] == "multiview"][keys + ["level"]].merge(
        m[m["tag"] == "baseline"][keys + ["level"]], on=keys, suffixes=("_mv", "_one"))
    models = [x for x in MODELS if x in set(pairs["model"])]
    if not models:
        return
    rows, depth = [], []
    for x in models:
        p = pairs[pairs["model"] == x]
        d = p[p["task"] == "depth_occlusion"]
        rows += [(f"{MODEL_TXT[x]} · one image", p["level_one"]), (f"{MODEL_TXT[x]} · four views", p["level_mv"])]
        depth += [((d["level_one"] == "pass").sum(), len(d)), ((d["level_mv"] == "pass").sum(), len(d))]
    n_cells = int(pairs.groupby("model").size().max())
    fig = plt.figure(figsize=(8.6, 1.95 + 0.42 * len(rows) + 0.5 + 0.1))
    ax = fig.add_subplot(111)
    top = _header(fig, "Four input views instead of one: which viewer tasks they recover",
                  "Front/left/back/right renders of the ground truth as input; rotated views are scored on 45° and top "
                  f"only, since side and back were inputs. {pairs['case_id'].nunique()} synthetic scenes, {n_cells} "
                  "task cells per model scored in both runs. Right: depth/occlusion cells that pass.",
                  LEVEL_HANDLES, axes_titles=False)
    _stacked(ax, rows, n_cells)
    for y, (k, n) in enumerate(depth[::-1]):
        ax.text(n_cells * 1.02, y, f"depth {k} of {n}", va="center", fontsize=9, color=INK2)
    fig.subplots_adjust(left=0.24, right=0.86, top=top, bottom=_bottom(fig, 0.5))
    _save(fig, "multiview_tasks.png")


# --------------------------------------------------------------------------------------------
def cleaned_vs_raw() -> None:
    raw = pd.read_csv(RESULTS / "3d_eval_metrics.csv")
    cln = pd.read_csv(RESULTS / "ablations" / "3d_eval_cleaned.csv")
    figs = [c for c in ("real_streamlines_vis2010", "real_flow_loops_vis2009") if c in set(cln["case_id"])]
    models = [m for m in MODELS if m in set(cln["model"])][::-1]
    fig_h = 1.95 + 0.42 * len(models) + 1.0
    fig, axes = plt.subplots(1, len(figs), figsize=(10.5, fig_h), sharey=True, squeeze=False,
                             gridspec_kw={"wspace": 0.06})
    top = _header(fig, "Removing figure clutter before reconstruction (real figures)",
                  "One run per model and figure. Similarity is to the image each run saw (raw or cleaned). "
                  "Real-figure poses are chosen by DINOv2 similarity to that same image, so the values are optimistic.",
                  _hollow_filled("raw figure", "cleaned figure"))
    for ax, case in zip(axes[0], figs):
        r = raw[raw["case_id"] == case].set_index("model")
        c = cln[cln["case_id"] == case].set_index("model")
        for y, m in enumerate(models):
            a, b = float(r.loc[m, "dinov2_front_vs_input"]), float(c.loc[m, "dinov2_front_vs_input"])
            ax.plot([a, b], [y, y], color=AXIS, linewidth=2, zorder=1, solid_capstyle="round")
            ax.scatter([a], [y], s=64, facecolor="#ffffff", edgecolor=MODEL_COLOR[m], linewidth=2, zorder=3)
            ax.scatter([b], [y], s=64, color=MODEL_COLOR[m], edgecolor="#ffffff", linewidth=1.2, zorder=4)
            ax.text(max(a, b) + 0.025, y, f"{b:.2f}  ({_delta_txt(a, b, False)})", va="center", fontsize=8.5,
                    color=INK2)
        ax.set_yticks(range(len(models)), [MODEL_TXT[m] for m in models])
        ax.set_ylim(-0.6, len(models) - 0.4)
        ax.set_xlim(0.15, 1.1)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(SCENE_TXT.get(case, case), loc="left", fontsize=10.5, fontweight="bold")
        ax.set_xlabel("front-view DINOv2 similarity to the input image", fontsize=9)
        _xgrid(ax)
    fig.subplots_adjust(left=0.13, right=0.97, top=top, bottom=_bottom(fig, 0.6))
    _save(fig, "cleaned_vs_raw.png")


def main() -> None:
    _style()
    task_outcomes()
    thickness_by_scene()
    multiview_vs_single()
    multiview_tasks()
    cleaned_vs_raw()


if __name__ == "__main__":
    main()
