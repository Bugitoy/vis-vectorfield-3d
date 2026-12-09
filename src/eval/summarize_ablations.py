"""Step 1.3b: Summarize the pilot improvement experiments into one table.

Reads the baseline (results/3d_eval_metrics.csv, seed 42 / first Meshy run) and the variant
evaluations (results/ablations/3d_eval_<tag>.csv, written by
`python -m src.eval.evaluate_3d --runs ... --tag <tag>`), and writes
results/ablations/step1_3b_summary.md (+ step1_3b_runs.csv with every run's key metrics).

Sections:
  1. Run-to-run spread (seeds 42/43/44; Meshy has no seed, so 3 repeat runs): mean, min-max.
  2. Multi-view vs single-view (synthetic cases): only angle_45 and top stay unseen in multi-view
     mode (front/side_90/back_180 are inputs), so the perceptual comparison uses those two.
  3. Cleaned vs raw input (real figures).
  4. Settings: Hunyuan3D-2.1 without background removal; TRELLIS.2 at resolution 1536.

Usage:
    uv run python -m src.eval.summarize_ablations
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.reconstruct.pilot_cases import PILOT_FIVE

RESULTS = Path("results")
ABL = RESULTS / "ablations"

# (csv tag or None for the baseline, row label in that csv) -> (model, variant, run)
RUNS: list[tuple[str | None, str, str, str, str]] = [
    (None, "tripo", "tripo", "single", "seed42"),
    (None, "meshy", "meshy", "single", "run1"),
    (None, "trellis2", "trellis2", "single", "seed42"),
    (None, "hunyuan3d", "hunyuan3d", "single", "seed42"),
    ("seeds", "tripo_s43", "tripo", "single", "seed43"),
    ("seeds", "tripo_s44", "tripo", "single", "seed44"),
    ("seeds", "meshy_r2", "meshy", "single", "run2"),
    ("seeds", "meshy_r3", "meshy", "single", "run3"),
    ("seeds", "trellis2_s43", "trellis2", "single", "seed43"),
    ("seeds", "trellis2_s44", "trellis2", "single", "seed44"),
    ("seeds", "hunyuan3d_s43", "hunyuan3d", "single", "seed43"),
    ("seeds", "hunyuan3d_s44", "hunyuan3d", "single", "seed44"),
    ("multiview", "tripo_mv", "tripo", "multiview", "seed42"),
    ("multiview", "meshy_mv", "meshy", "multiview", "run1"),
    ("cleaned", "tripo", "tripo", "cleaned", "seed42"),
    ("cleaned", "meshy", "meshy", "cleaned", "run1"),
    ("cleaned", "trellis2", "trellis2", "cleaned", "seed42"),
    ("cleaned", "hunyuan3d", "hunyuan3d", "cleaned", "seed42"),
    ("settings", "hunyuan3d_norembg", "hunyuan3d", "no_rembg", "seed42"),
    ("settings", "trellis2_res1536", "trellis2", "res1536", "seed42"),
]

SYN_METRICS = {
    "thickness_vs_gt": "thickness vs GT",
    "n_components_0p1pct": "pieces",
    "relative_bloat_surface": "bloat",
    "best_dilated_voxel_iou": "voxel IoU",
    "dinov2_front_0": "DINO front",
    "dinov2_novel_mean": "DINO novel",
    "dinov2_front_to_novel_drop": "DINO drop",
}
REAL_METRICS = {
    "thickness_ratio": "thickness",
    "n_components_0p1pct": "pieces",
    "voxel_filled_fill_64": "voxel fill",
    "dinov2_front_vs_input": "DINO front vs input",
}
UNSEEN_IN_MV = ["angle_45", "top"]


def load_runs() -> pd.DataFrame:
    frames = []
    for tag, label, model, variant, run in RUNS:
        path = RESULTS / "3d_eval_metrics.csv" if tag is None else ABL / f"3d_eval_{tag}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        df = df[df["model"] == label].copy()
        if df.empty:
            continue
        df["label"], df["model"], df["variant"], df["run"] = label, model, variant, run
        frames.append(df)
    if not frames:
        raise SystemExit("No evaluation CSVs found; run src.eval.evaluate_3d first.")
    out = pd.concat(frames, ignore_index=True)
    # The variant tables also hold the Pass 2 scenes (Step 2.2); this summary covers the pilot cases only,
    # which figure_task_matrix_full.md compares against the Pass 2 single-view runs instead.
    out = out[out["case_id"].isin({c.case_id for c in PILOT_FIVE})].reset_index(drop=True)
    if all(f"dinov2_{v}" in out.columns for v in UNSEEN_IN_MV):
        out["dinov2_unseen_mean"] = out[[f"dinov2_{v}" for v in UNSEEN_IN_MV]].mean(axis=1)
    return out


def _fmt(x: float, metric: str) -> str:
    if pd.isna(x):
        return "–"
    if metric.startswith("n_components"):
        return f"{x:.0f}"
    return f"{x:.2f}"


def spread_table(df: pd.DataFrame) -> str:
    single = df[df["variant"] == "single"]
    lines = []
    for kind, metrics in (("synthetic", SYN_METRICS), ("real", REAL_METRICS)):
        keys = [m for m in metrics if m in single.columns]
        lines.append(f"\n**{kind.capitalize()} cases** (mean [min–max] over runs; n = runs)\n")
        lines.append("| Case | Model | n | " + " | ".join(metrics[m] for m in keys) + " |")
        lines.append("|---|---|---|" + "---|" * len(keys))
        sub = single[single["kind"] == kind]
        for (case, model), g in sub.groupby(["case_id", "model"], sort=False):
            cells = []
            for m in keys:
                v = g[m].astype(float)
                cells.append(
                    _fmt(v.mean(), m) if len(v) == 1 else f"{_fmt(v.mean(), m)} [{_fmt(v.min(), m)}–{_fmt(v.max(), m)}]"
                )
            lines.append(f"| {case} | {model} | {len(g)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def compare_table(df: pd.DataFrame, variant: str, kind: str, metrics: dict[str, str]) -> str:
    """Variant vs. the single-view runs of the same model (mean and range over seeds)."""
    var = df[(df["variant"] == variant) & (df["kind"] == kind)]
    if var.empty:
        return "_No runs yet._"
    keys = [m for m in metrics if m in df.columns]
    lines = [
        "| Case | Model | " + " | ".join(f"{metrics[m]}: single → {variant}" for m in keys) + " |",
        "|---|---|" + "---|" * len(keys),
    ]
    for _, row in var.iterrows():
        base = df[(df["variant"] == "single") & (df["case_id"] == row["case_id"]) & (df["model"] == row["model"])]
        cells = []
        for m in keys:
            b = base[m].astype(float).dropna()
            if b.empty:
                bs = "–"
            elif len(b) == 1:
                bs = _fmt(b.iloc[0], m)
            else:
                bs = f"{_fmt(b.mean(), m)} [{_fmt(b.min(), m)}–{_fmt(b.max(), m)}]"
            cells.append(f"{bs} → **{_fmt(float(row[m]), m)}**")
        lines.append(f"| {row['case_id']} | {row['model']} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    df = load_runs()
    ABL.mkdir(parents=True, exist_ok=True)
    keep = ["case_id", "kind", "model", "variant", "run", "label", "alignment_mode", "is_watertight"]
    keep += [c for c in list(SYN_METRICS) + list(REAL_METRICS) + ["dinov2_unseen_mean"] if c in df.columns]
    df[keep].to_csv(ABL / "step1_3b_runs.csv", index=False)

    mv_metrics = {**SYN_METRICS}
    if "dinov2_unseen_mean" in df.columns:
        mv_metrics = {k: v for k, v in SYN_METRICS.items() if k not in ("dinov2_novel_mean", "dinov2_front_to_novel_drop")}
        mv_metrics["dinov2_unseen_mean"] = "DINO unseen (45°, top)"

    md = [
        "# Step 1.3b pilot improvement experiments",
        "",
        "Generated by `src/eval/summarize_ablations.py` from `results/3d_eval_metrics.csv` and "
        "`results/ablations/3d_eval_*.csv`. Single-view baseline = seed 42 (Meshy: run 1).",
        "",
        "## 1. Run-to-run spread (single view)",
        spread_table(df),
        "",
        "## 2. Multi-view vs single-view (synthetic)",
        "Multi-view inputs: GT renders from the front, left, back and right "
        "(`data/ablations/multiview_inputs`). The eval's side_90 and back_180 views were inputs here, "
        "so the perceptual column uses only the views no run saw (angle_45, top).",
        "",
        compare_table(df, "multiview", "synthetic", mv_metrics),
        "",
        "## 3. Cleaned vs raw input (real figures)",
        "Cleaning: `src/data/clean_figure.py` (2010: thin bounding-box outline removed; 2009: wall "
        "panels and floor corners removed). DINO front is measured against the input the model saw.",
        "",
        compare_table(df, "cleaned", "real", REAL_METRICS),
        "",
        "## 4. Settings",
        "### Hunyuan3D-2.1 without background removal (synthetic)",
        compare_table(df, "no_rembg", "synthetic", SYN_METRICS),
        "",
        "### TRELLIS.2 at resolution 1536",
    ]
    if (df["variant"] == "res1536").any():
        md += [compare_table(df, "res1536", "synthetic", SYN_METRICS), "", compare_table(df, "res1536", "real", REAL_METRICS), ""]
    else:
        md += ["_No runs yet._", ""]
    out = ABL / "step1_3b_summary.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"Wrote {out} and {ABL / 'step1_3b_runs.csv'} ({len(df)} runs)")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
