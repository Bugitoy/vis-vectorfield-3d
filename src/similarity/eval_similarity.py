"""Step 2.1: Formal typology retrieval benchmark for DINOv2, SigLIP 2 and their hybrid.

Every labeled figure queries the other labeled figures; a neighbour is relevant if it shares the
query's label. Reports Precision@5, Recall@10 and mAP, each beside its chance level (the share of
relevant candidates), for:

  * relevance types: encoding (shares at least one VIS30K encoding label), dim (same 2D/3D label),
    and flow (both figures come from papers whose title/keywords match the flow/vector-field
    terms in src/data/audit_vis30k.py; keyword-derived, so noisy);
  * groups: all queries, per encoding label (relevance = has that label), 2D vs 3D queries, venue;
  * encoders: DINOv2, SigLIP 2 and the hybrid score alpha * DINOv2 + (1 - alpha) * SigLIP 2, with an
    alpha sweep from 0 (SigLIP 2) to 1 (DINOv2).

Figures from the query's own paper are excluded from its candidates by default: subfigures of one
paper usually share their encoding, so counting them rewards finding the same paper, not the same
kind of figure. `--include-same-paper` keeps them (reported as a separate column in the summary).

Usage:
    uv run python -m src.similarity.eval_similarity --tag pilot
    uv run python -m src.similarity.eval_similarity --tag full
Writes results/similarity_eval_<tag>.csv (one row per encoder x relevance x group) and
results/similarity_eval_<tag>.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

K_PREC, K_REC = 5, 10
ALPHAS = [round(a, 1) for a in np.arange(0.0, 1.01, 0.1)]
CHUNK = 256


def as_list(x) -> list[str]:
    if x is None:
        return []
    if isinstance(x, float) and np.isnan(x):
        return []
    return [str(v).strip().lower() for v in list(x) if str(v).strip()]


def load(tag: str, emb_dir: Path, manifest: Path | None) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    manifest = manifest or Path(f"data/vis30k/manifest_{tag}.parquet")
    df = pd.read_parquet(manifest).reset_index(drop=True)
    ids = json.loads((emb_dir / f"{tag}_ids.json").read_text(encoding="utf-8"))
    if len(ids) != len(df) or any(a != b for a, b in zip(ids, df["image_id"].astype(str))):
        raise SystemExit(f"{manifest} and {emb_dir}/{tag}_ids.json do not list the same figures in the same order")
    emb = {name: np.load(emb_dir / f"{tag}_{name}.npy").astype(np.float32) for name in ("dinov2", "siglip2")}
    for name, e in emb.items():
        if not np.allclose(np.linalg.norm(e, axis=1), 1.0, atol=1e-2):
            raise SystemExit(f"{name} embeddings are not L2-normalized")
    df["enc"] = df["encoding_types"].map(as_list)
    df["dims"] = df["dim_types"].map(as_list)
    df["paper"] = df["paper_doi"].fillna("").astype(str).str.strip().str.lower()
    no_doi = df["paper"] == ""
    df.loc[no_doi, "paper"] = "title:" + df.loc[no_doi, "paper_title"].fillna("").astype(str).str.strip().str.lower()
    return df, emb


def evaluate(
    emb: dict[str, np.ndarray],
    alpha: float,
    queries: np.ndarray,
    pool: np.ndarray,
    relevant: np.ndarray,
    paper: np.ndarray,
    exclude_same_paper: bool,
) -> pd.DataFrame:
    """Per-query P@5, R@10, AP and chance level. `relevant` is a (len(queries), len(pool)) bool matrix."""
    pool_paper = paper[pool]
    out = []
    for s in range(0, len(queries), CHUNK):
        q = queries[s : s + CHUNK]
        score = np.zeros((len(q), len(pool)), dtype=np.float32)
        if alpha > 0:
            score += alpha * (emb["dinov2"][q] @ emb["dinov2"][pool].T)
        if alpha < 1:
            score += (1 - alpha) * (emb["siglip2"][q] @ emb["siglip2"][pool].T)
        valid = pool[None, :] != q[:, None]
        if exclude_same_paper:
            valid &= pool_paper[None, :] != paper[q][:, None]
        rel = relevant[s : s + CHUNK] & valid
        score = np.where(valid, score, -np.inf)
        order = np.argsort(-score, axis=1, kind="stable")
        ranked = np.take_along_axis(rel, order, axis=1)
        n_rel = rel.sum(axis=1)
        n_valid = valid.sum(axis=1)
        hits = np.cumsum(ranked, axis=1)
        ranks = np.arange(1, ranked.shape[1] + 1)
        with np.errstate(invalid="ignore", divide="ignore"):
            ap = (ranked * hits / ranks).sum(axis=1) / n_rel
            out.append(pd.DataFrame({
                "query": q,
                "p_at_5": ranked[:, :K_PREC].mean(axis=1),
                "r_at_10": ranked[:, :K_REC].sum(axis=1) / n_rel,
                "ap": ap,
                "chance": n_rel / n_valid,
                "n_rel": n_rel,
            }))
    res = pd.concat(out, ignore_index=True)
    return res[res["n_rel"] > 0]  # a query with nothing relevant to find has no P/R/AP


def summarize(per_query: pd.DataFrame) -> dict:
    return {
        "n_queries": len(per_query),
        "p_at_5": per_query["p_at_5"].mean(),
        "r_at_10": per_query["r_at_10"].mean(),
        "map": per_query["ap"].mean(),
        "chance": per_query["chance"].mean(),
    }


def encoder_name(alpha: float) -> str:
    return {1.0: "dinov2", 0.0: "siglip2"}.get(alpha, f"hybrid_{alpha:.1f}")


def run(df: pd.DataFrame, emb: dict[str, np.ndarray], tag: str, same_paper_modes: list[bool]) -> pd.DataFrame:
    paper = df["paper"].to_numpy()
    labels = sorted({lab for labs in df["enc"] for lab in labs})
    enc_hot = np.array([[lab in labs for lab in labels] for labs in df["enc"]], dtype=bool)
    enc_pool = np.where(enc_hot.any(axis=1))[0]
    dim_pool = np.where(df["dims"].map(len) > 0)[0]
    is_3d = df["is_3d"].to_numpy(dtype=bool)
    flow = df["is_flow_candidate"].to_numpy(dtype=bool)
    every = np.arange(len(df))
    venue = df["conference"].astype(str).to_numpy()

    # Relevance matrices are query x pool; built once per relevance type.
    rel_enc = (enc_hot[enc_pool].astype(np.uint8) @ enc_hot[enc_pool].T.astype(np.uint8)) > 0
    rel_dim = is_3d[dim_pool][:, None] == is_3d[dim_pool][None, :]
    flow_q = every[flow]
    rel_flow = np.broadcast_to(flow[None, :], (len(flow_q), len(every)))

    rows = []

    def record(alpha, relevance, kind, group, per_query, exclude):
        rows.append({"tag": tag, "encoder": encoder_name(alpha), "alpha": alpha, "relevance": relevance,
                     "same_paper": "excluded" if exclude else "included", "group_kind": kind, "group": group,
                     **summarize(per_query)})

    for exclude in same_paper_modes:
        for alpha in ALPHAS:
            pq = evaluate(emb, alpha, enc_pool, enc_pool, rel_enc, paper, exclude)
            record(alpha, "encoding", "all", "all", pq, exclude)
            pqd = evaluate(emb, alpha, dim_pool, dim_pool, rel_dim, paper, exclude)
            record(alpha, "dim", "all", "all", pqd, exclude)
            pqf = evaluate(emb, alpha, flow_q, every, rel_flow, paper, exclude)
            record(alpha, "flow", "all", "all", pqf, exclude)
            print(f"same-paper {'excluded' if exclude else 'included'} | alpha {alpha:.1f}: encoding P@5 "
                  f"{pq['p_at_5'].mean():.3f}, 2D/3D P@5 {pqd['p_at_5'].mean():.3f}, flow P@5 {pqf['p_at_5'].mean():.3f}",
                  flush=True)
            if alpha not in (0.0, 0.5, 1.0) or not exclude:
                continue
            # Breakdowns for the two encoders and the equal-weight hybrid.
            pos_in_pool = {g: i for i, g in enumerate(enc_pool)}
            for d3, name in ((False, "2D queries"), (True, "3D queries")):
                sel = pq[[is_3d[g] == d3 and g in pos_in_pool for g in pq["query"]]]
                sel = sel[[len(df["dims"].iat[g]) > 0 for g in sel["query"]]]
                record(alpha, "encoding", "dim", name, sel, exclude)
                record(alpha, "dim", "dim", name, pqd[[is_3d[g] == d3 for g in pqd["query"]]], exclude)
            for v in sorted(set(venue[enc_pool])):
                record(alpha, "encoding", "venue", v, pq[[venue[g] == v for g in pq["query"]]], exclude)
            for j, lab in enumerate(labels):
                q_idx = np.where(enc_hot[enc_pool, j])[0]
                rel = np.broadcast_to(enc_hot[enc_pool, j][None, :], (len(q_idx), len(enc_pool)))
                pql = evaluate(emb, alpha, enc_pool[q_idx], enc_pool, rel, paper, exclude)
                record(alpha, f"label:{lab}", "label", lab, pql, exclude)
    return pd.DataFrame(rows)


def fmt(x: float) -> str:
    return f"{x:.2f}"


def write_markdown(res: pd.DataFrame, tag: str, df: pd.DataFrame, path: Path) -> None:
    ex = res[res["same_paper"] == "excluded"]
    main = ex[(ex["group_kind"] == "all") & ex["alpha"].isin([1.0, 0.0, 0.5])]
    names = {"dinov2": "DINOv2", "siglip2": "SigLIP 2", "hybrid_0.5": "Hybrid (0.5)"}
    rel_names = {"encoding": "Same encoding", "dim": "Same 2D/3D", "flow": "Flow paper"}
    md = [f"# Similarity benchmark ({tag})", "",
          f"Generated by `src/similarity/eval_similarity.py` from {len(df):,} figures. Figures from the query's own "
          "paper are excluded from its candidates unless stated. Chance = the share of candidates that are relevant "
          "(what a random ranking scores for P@5 and, roughly, for mAP).", ""]
    md += ["## Overall", "", "| Relevance | Queries | Chance | Encoder | P@5 | R@10 | mAP |", "|---|---|---|---|---|---|---|"]
    for rel in ("encoding", "dim", "flow"):
        for enc in ("dinov2", "siglip2", "hybrid_0.5"):
            r = main[(main["relevance"] == rel) & (main["encoder"] == enc)]
            if r.empty:
                continue
            r = r.iloc[0]
            md.append(f"| {rel_names[rel]} | {r.n_queries:,} | {fmt(r.chance)} | {names[enc]} | {fmt(r.p_at_5)} | "
                      f"{fmt(r.r_at_10)} | {fmt(r['map'])} |")
    md += ["", "Flow relevance is keyword-derived (paper title and author keywords), so it is a noisy label.", ""]

    sweep = ex[(ex["group_kind"] == "all")].pivot_table(index="alpha", columns="relevance", values="map")
    md += ["## Hybrid weight sweep (mAP)", "", "alpha = weight on DINOv2; 0 = SigLIP 2 only, 1 = DINOv2 only.", "",
           "| alpha | " + " | ".join(rel_names[c] for c in sweep.columns) + " |",
           "|---|" + "---|" * len(sweep.columns)]
    for a, row in sweep.iterrows():
        md.append(f"| {a:.1f} | " + " | ".join(fmt(row[c]) for c in sweep.columns) + " |")
    best = sweep.idxmax()
    md += ["", "Best alpha: " + ", ".join(f"{rel_names[c]} {best[c]:.1f}" for c in sweep.columns) + ".", ""]

    if (res["same_paper"] == "included").any():
        inc = res[(res["same_paper"] == "included") & (res["group_kind"] == "all") & res["alpha"].isin([1.0, 0.0, 0.5])]
        md += ["## Effect of counting same-paper neighbours (P@5)", "", "| Relevance | Encoder | Excluded | Included |",
               "|---|---|---|---|"]
        for rel in ("encoding", "dim", "flow"):
            for enc in ("dinov2", "siglip2", "hybrid_0.5"):
                a = main[(main["relevance"] == rel) & (main["encoder"] == enc)]
                b = inc[(inc["relevance"] == rel) & (inc["encoder"] == enc)]
                if a.empty or b.empty:
                    continue
                md.append(f"| {rel_names[rel]} | {names[enc]} | {fmt(a.iloc[0].p_at_5)} | {fmt(b.iloc[0].p_at_5)} |")
        md.append("")

    def breakdown(kind: str, title: str, rel_filter) -> None:
        sub = ex[(ex["group_kind"] == kind) & ex["alpha"].isin([1.0, 0.0, 0.5])]
        sub = sub[sub["relevance"].map(rel_filter)]
        if sub.empty:
            return
        md.extend([f"## {title} (P@5 / mAP)", "", "| Group | Relevance | Queries | Chance | DINOv2 | SigLIP 2 | Hybrid (0.5) |",
                   "|---|---|---|---|---|---|---|"])
        for (grp, rel), g in sub.groupby(["group", "relevance"], sort=False):
            by = {r.encoder: r for r in g.itertuples()}
            if not all(k in by for k in ("dinov2", "siglip2", "hybrid_0.5")):
                continue
            first = by["dinov2"]
            cells = [f"{fmt(by[k].p_at_5)} / {fmt(by[k].map)}" for k in ("dinov2", "siglip2", "hybrid_0.5")]
            md.append(f"| {grp} | {rel_names.get(rel, 'Has this label')} | {first.n_queries:,} | {fmt(first.chance)} | "
                      + " | ".join(cells) + " |")
        md.append("")

    breakdown("label", "By encoding label", lambda r: r.startswith("label:"))
    breakdown("dim", "2D vs 3D queries", lambda r: r in ("encoding", "dim"))
    breakdown("venue", "By venue", lambda r: r == "encoding")
    path.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--embeddings-dir", type=Path, default=Path("data/embeddings"))
    ap.add_argument("--include-same-paper", action="store_true",
                    help="also report scores with same-paper neighbours counted")
    args = ap.parse_args()

    df, emb = load(args.tag, args.embeddings_dir, args.manifest)
    modes = [True, False] if args.include_same_paper else [True]
    res = run(df, emb, args.tag, modes)
    out_csv = Path(f"results/similarity_eval_{args.tag}.csv")
    res.round(4).to_csv(out_csv, index=False)
    write_markdown(res, args.tag, df, out_csv.with_suffix(".md"))
    print(f"Wrote {len(res)} rows to {out_csv} and {out_csv.with_suffix('.md')}")


if __name__ == "__main__":
    main()
