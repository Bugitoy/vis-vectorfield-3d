"""Step 2.3: Similarity-vs-task alignment (Pillar 2 x Pillar 3).

Do DINOv2 / SigLIP 2 nearest neighbours support the same viewer tasks as the query figure?

Pool: the 367 VIS30K candidates of the real-figure curation (results/figures/curation/candidates.csv:
the best text matches to 3D vector-field prompts plus the figures VIS30K labels 3D from flow
papers). Each is labelled by eye (configs/vis30k_task_labels.yaml, labelled in-session on the
sheets this module draws), with the benchmark's task rubric read as "could a viewer attempt it":

  vf      a vector-field (flow) visualization at all; 0 = chart, GUI, photo, diagram, scalar or tensor field
  enc     main encoding: lines, tubes, glyphs, surface (ribbons, stream/path surfaces), texture (LIC/spots),
          volume, mixed (several in one figure), other
  cp      a critical point (source, sink, saddle, centre/focus) is shown or marked
  adv     an integral curve or surface can be followed from A to B
  swirl   swirling or rotational motion is visible
  speed   magnitude is readable: a colour key / legend, or glyph size that varies with magnitude
          (as for the benchmark's real figures: colour without a key does not count)
  depth   a 3D rendering with depth cues (shading, occlusion, perspective), not a 2D plot or slice
A figure with several panels gets the union over its panels. Non-vector-field figures support no
task.

Scoring: every vector-field figure queries the rest of the pool (figures from its own paper
excluded, as in eval_similarity). For each task, over the queries that support it, P@5 = share of
the top 5 neighbours that also support it, beside chance (the share of candidates that do). The
task profile (the set of the five tasks) is compared by Jaccard similarity between the query and each
top-5 neighbour, beside the mean Jaccard to every candidate.

Usage:
    uv run python -m src.similarity.task_alignment sheets   # results/figures/task_labels/ (gitignored)
    uv run python -m src.similarity.task_alignment score
Writes results/similarity_task_alignment.{csv,md} and results/charts/similarity_task_alignment.png.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image, ImageDraw, ImageFont

CANDIDATES = Path("results/figures/curation/candidates.csv")
LABELS = Path("configs/vis30k_task_labels.yaml")
SHEET_DIR = Path("results/figures/task_labels")
EMB_DIR = Path("data/embeddings")
MANIFEST = Path("data/vis30k/manifest_full.parquet")
RESULTS = Path("results")
TASKS = ["cp", "adv", "swirl", "speed", "depth"]
TASK_TXT = {"cp": "Critical point", "adv": "Advection", "swirl": "Swirl", "speed": "Speed (keyed)",
            "depth": "3D depth cues"}
K = 5
BOOT = 2000
COLS, ROWS, CELL_W, CELL_H, CAP_H = 4, 3, 460, 340, 40


def pool() -> pd.DataFrame:
    c = pd.read_csv(CANDIDATES)
    return c.sort_values("rank").reset_index(drop=True)


def sheets() -> None:
    c = pool()
    SHEET_DIR.mkdir(parents=True, exist_ok=True)
    try:
        font = ImageFont.truetype("arial.ttf", 15)
        small = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = small = ImageFont.load_default()
    per = COLS * ROWS
    for s in range(0, len(c), per):
        sheet = Image.new("RGB", (COLS * CELL_W, ROWS * (CELL_H + CAP_H)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, row in enumerate(c.iloc[s:s + per].itertuples()):
            x, y = (k % COLS) * CELL_W, (k // COLS) * (CELL_H + CAP_H)
            try:
                im = Image.open(row.local_path).convert("RGB")
                im.thumbnail((CELL_W - 10, CELL_H - 10))
                sheet.paste(im, (x + (CELL_W - im.width) // 2, y + (CELL_H - im.height) // 2))
            except OSError:
                draw.text((x + 10, y + 10), "missing image", fill="red", font=font)
            draw.rectangle([x + 2, y + 2, x + CELL_W - 3, y + CELL_H + CAP_H - 3], outline="#bbbbbb")
            draw.text((x + 6, y + CELL_H + 2), f"#{row.rank}  {row.image_id}", fill="black", font=font)
            draw.text((x + 6, y + CELL_H + 20), str(row.paper_title)[:62], fill="#555555", font=small)
        out = SHEET_DIR / f"labels_{s // per + 1:02d}.jpg"
        sheet.save(out, quality=88)
    print(f"Wrote {-(-len(c) // per)} sheets ({len(c)} figures) -> {SHEET_DIR}")


def load_labels() -> pd.DataFrame:
    raw = yaml.safe_load(LABELS.read_text(encoding="utf-8")) or {}
    rows = []
    for image_id, v in raw.items():
        r = {"image_id": image_id, "vf": int(v.get("vf", 0)), "enc": v.get("enc", "")}
        for t in TASKS:
            r[t] = int(v.get(t, 0)) if r["vf"] else 0
        rows.append(r)
    return pd.DataFrame(rows)


def _embeddings(ids: list[str]) -> dict[str, np.ndarray]:
    all_ids = json.loads((EMB_DIR / "full_ids.json").read_text(encoding="utf-8"))
    pos = {i: k for k, i in enumerate(all_ids)}
    idx = np.array([pos[i] for i in ids])
    out = {}
    for name in ("dinov2", "siglip2"):
        e = np.load(EMB_DIR / f"full_{name}.npy", mmap_mode="r")[idx].astype(np.float32)
        out[name] = e / np.linalg.norm(e, axis=1, keepdims=True)
    return out


def _boot(vals: dict[str, np.ndarray], groups: np.ndarray, reps: int = BOOT, seed: int = 0) -> dict[str, tuple[float, float]]:
    """95% intervals of each per-query mean, resampling papers (a paper's queries are not independent).
    All arrays in `vals` share the same queries and the same resamples, so differences are paired."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    members = [np.where(groups == g)[0] for g in uniq]
    draws = {k: np.empty(reps) for k in vals}
    for r in range(reps):
        pick = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
        for k, v in vals.items():
            draws[k][r] = v[pick].mean()
    return {k: (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))) for k, d in draws.items()}


def score() -> None:
    lab = load_labels()
    c = pool()[["image_id", "paper_doi", "paper_title", "source"]]
    df = c.merge(lab, on="image_id", how="inner").reset_index(drop=True)
    missing = sorted(set(c["image_id"]) - set(lab["image_id"]))
    if missing:
        print(f"WARNING: {len(missing)} pool figures have no label yet; scoring the {len(df)} labelled ones")
    emb = _embeddings(df["image_id"].tolist())
    sims = {"DINOv2": emb["dinov2"] @ emb["dinov2"].T, "SigLIP 2": emb["siglip2"] @ emb["siglip2"].T}
    sims["Hybrid (0.5)"] = 0.5 * sims["DINOv2"] + 0.5 * sims["SigLIP 2"]
    paper = df["paper_doi"].fillna(df["paper_title"]).to_numpy()
    same_paper = paper[:, None] == paper[None, :]
    task_m = df[TASKS].to_numpy().astype(bool)
    vf = df["vf"].to_numpy().astype(bool)
    enc = df["enc"].to_numpy()
    same_enc = (enc[:, None] == enc[None, :]) & vf[None, :]
    queries = np.where(vf)[0]

    def jac(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        inter, union = (a & b).sum(-1), (a | b).sum(-1)
        return np.where(union > 0, inter / np.maximum(union, 1), 1.0)

    # per measure: the queries it is asked over, and for each encoder the per-query P@5 and chance
    per_q: dict[str, dict] = {}
    for enc_name, S in sims.items():
        S = S.copy()
        S[same_paper] = -np.inf  # also removes the query itself
        top = np.argsort(-S, axis=1)[:, :K]
        ok = ~same_paper
        for t_i, t in enumerate(TASKS):
            q = queries[task_m[queries, t_i]]
            chance = (ok[q] & task_m[None, :, t_i]).sum(axis=1) / ok[q].sum(axis=1)
            per_q.setdefault(t, {"q": q, "chance": chance})[enc_name] = task_m[top[q], t_i].mean(axis=1)
        q = queries
        per_q.setdefault("profile_jaccard", {"q": q, "chance": np.array(
            [jac(task_m[i][None, :], task_m[ok[i]]).mean() for i in q])})[enc_name] = \
            jac(task_m[q][:, None, :], task_m[top[q]]).mean(axis=1)
        per_q.setdefault("same_encoding", {"q": q, "chance": np.array(
            [same_enc[i, ok[i]].mean() for i in q])})[enc_name] = same_enc[q[:, None], top[q]].mean(axis=1)
        per_q.setdefault("is_vector_field", {"q": q, "chance": np.array(
            [vf[ok[i]].mean() for i in q])})[enc_name] = vf[top[q]].mean(axis=1)

    rows = []
    encs = list(sims)
    for m, d in per_q.items():
        vals = {e: d[e] for e in encs} | {f"{e} - DINOv2": d[e] - d["DINOv2"] for e in encs[1:]}
        ci = _boot(vals, paper[d["q"]])
        for e in encs:
            rows.append({"encoder": e, "measure": m, "queries": len(d["q"]), "papers": len(np.unique(paper[d["q"]])),
                         "p_at_5": d[e].mean(), "ci_lo": ci[e][0], "ci_hi": ci[e][1], "chance": d["chance"].mean(),
                         "diff_vs_dinov2": (d[e] - d["DINOv2"]).mean() if e != "DINOv2" else np.nan,
                         "diff_ci_lo": ci[f"{e} - DINOv2"][0] if e != "DINOv2" else np.nan,
                         "diff_ci_hi": ci[f"{e} - DINOv2"][1] if e != "DINOv2" else np.nan})
    out = pd.DataFrame(rows)
    out["lift"] = out["p_at_5"] / out["chance"]
    out.round(4).to_csv(RESULTS / "similarity_task_alignment.csv", index=False)
    (RESULTS / "similarity_task_alignment.md").write_text(render_markdown(out, df), encoding="utf-8")
    print(out[["encoder", "measure", "queries", "p_at_5", "ci_lo", "ci_hi", "chance", "lift", "diff_vs_dinov2",
               "diff_ci_lo", "diff_ci_hi"]].round(3).to_string(index=False))
    plot(out)


MEASURE_TXT = {**TASK_TXT, "profile_jaccard": "Task profile (Jaccard)", "same_encoding": "Same encoding",
               "is_vector_field": "Neighbour is a vector field"}


def render_markdown(out: pd.DataFrame, df: pd.DataFrame) -> str:
    n_vf = int(df["vf"].sum())
    encs = list(out["encoder"].unique())
    md = ["# Similarity vs. viewer tasks (Step 2.3)", "",
          f"{len(df)} labelled VIS30K figures from the real-figure curation pool, {n_vf} of them vector-field figures. "
          "Labels: `configs/vis30k_task_labels.yaml` (by eye, one rater; definitions in `src/similarity/task_alignment.py`). "
          f"Each vector-field figure queries the rest of the pool, figures from its own paper excluded. P@{K} = share of "
          f"the top {K} neighbours that support the same task (over the queries that support it); chance = share of the "
          "candidates that do; lift = P@5 / chance. Brackets are 95% intervals from resampling papers "
          f"({BOOT} draws), since figures of one paper are not independent queries.", "",
          "## Task support in the pool", "",
          "| Task | Vector-field figures supporting it |", "|---|---|"]
    for t in TASKS:
        md.append(f"| {TASK_TXT[t]} | {int(df[t].sum())} of {n_vf} |")
    md += ["", "## Do neighbours support the same tasks?", "",
           "| Measure | Queries (papers) | Chance | " + " | ".join(f"{e} P@5 [95% CI]" for e in encs) + " |",
           "|---|---|---|" + "---|" * len(encs)]
    for m in out["measure"].unique():
        s = out[out["measure"] == m].set_index("encoder")
        md.append(f"| {MEASURE_TXT[m]} | {int(s['queries'].iloc[0])} ({int(s['papers'].iloc[0])}) | {s['chance'].iloc[0]:.2f} | " +
                  " | ".join(f"{s.loc[e, 'p_at_5']:.2f} [{s.loc[e, 'ci_lo']:.2f}, {s.loc[e, 'ci_hi']:.2f}]" for e in encs) + " |")
    md += ["", "## Encoders compared with DINOv2 (paired, same queries)", "",
           "| Measure | " + " | ".join(f"{e} − DINOv2 [95% CI]" for e in encs[1:]) + " |", "|---|" + "---|" * (len(encs) - 1)]
    for m in out["measure"].unique():
        s = out[out["measure"] == m].set_index("encoder")
        cells = []
        for e in encs[1:]:
            d, lo, hi = s.loc[e, "diff_vs_dinov2"], s.loc[e, "diff_ci_lo"], s.loc[e, "diff_ci_hi"]
            cells.append(f"{d:+.2f} [{lo:+.2f}, {hi:+.2f}]" + (" *" if lo > 0 or hi < 0 else ""))
        md.append(f"| {MEASURE_TXT[m]} | " + " | ".join(cells) + " |")
    md += ["", "_* = the interval excludes 0._", "",
           "## Encodings in the pool", "", "| Encoding | Vector-field figures |", "|---|---|"]
    for e, n in df[df["vf"] == 1]["enc"].value_counts().items():
        md.append(f"| {e} | {n} |")
    md += ["", "## Caveats", "",
           "* One rater, who also chose the rubric; a second rater on a subset would give agreement.",
           "* The pool is the curation pool, already enriched for 3D flow figures by text search and VIS30K's 3D label, "
           "so chance is high for depth and for \"neighbour is a vector field\", and lifts there are small by construction.",
           "* Speed counts only keyed colour or magnitude-scaled glyphs, so it rewards figures with legends: an encoder "
           "that reads text can match on the key itself.", ""]
    return "\n".join(md)


ENC_COLOR = {"DINOv2": "#257de0", "SigLIP 2": "#f47230", "Hybrid (0.5)": "#00b894"}  # categorical slots 1-3


def plot(out: pd.DataFrame) -> None:
    from matplotlib.lines import Line2D

    from src.eval import plot_comparisons as pc

    pc._style()
    measures = list(out["measure"].unique())
    encs = list(out["encoder"].unique())
    fig = pc.plt.figure(figsize=(9.6, 6.6))
    handles = [Line2D([], [], marker="o", linestyle="", color=ENC_COLOR[e], markeredgecolor="#ffffff", markersize=8,
                      label=e) for e in encs]
    handles.append(Line2D([], [], marker="|", linestyle="", color=pc.INK, markersize=14, markeredgewidth=2,
                          label="chance (pool share)"))
    top = pc._header(fig, "Do image-similarity neighbours support the same viewer tasks?",
                     f"{int(out['queries'].max())} vector-field figures of the VIS30K curation pool, each querying the rest "
                     f"(own paper excluded). P@{K}: share of the top {K} neighbours that support the task, over the queries "
                     "that support it. Whiskers: 95% intervals from resampling papers.", handles=handles,
                     axes_titles=False)
    ax = fig.add_axes([0.3, 0.11, 0.66, top - 0.12])
    off = {e: (k - (len(encs) - 1) / 2) * 0.22 for k, e in enumerate(encs)}
    for i, m in enumerate(measures):
        s = out[out["measure"] == m].set_index("encoder")
        ch = float(s["chance"].iloc[0])
        ax.plot([ch, ch], [i - 0.36, i + 0.36], color=pc.INK, linewidth=2, solid_capstyle="butt", zorder=2)
        for e in encs:
            y = i + off[e]
            ax.plot([s.loc[e, "ci_lo"], s.loc[e, "ci_hi"]], [y, y], color=ENC_COLOR[e], linewidth=2,
                    solid_capstyle="round", zorder=3)
            ax.scatter([s.loc[e, "p_at_5"]], [y], s=64, color=ENC_COLOR[e], edgecolor="#ffffff", linewidth=1.2, zorder=4)
    ax.set_yticks(range(len(measures)),
                  [f"{MEASURE_TXT[m]}  ({int(out[out['measure'] == m]['queries'].iloc[0])} queries)" for m in measures],
                  fontsize=9.5)
    ax.set_ylim(len(measures) - 0.5, -0.5)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"P@{K}  (task profile: mean Jaccard of the query's and each neighbour's task set)", fontsize=9.5)
    pc._xgrid(ax)
    pc._save(fig, "similarity_task_alignment.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Similarity-vs-task alignment on the VIS30K curation pool.")
    ap.add_argument("cmd", choices=["sheets", "score"])
    a = ap.parse_args()
    sheets() if a.cmd == "sheets" else score()
