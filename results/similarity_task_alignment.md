# Similarity vs. viewer tasks (Step 2.3)

367 labelled VIS30K figures from the real-figure curation pool, 259 of them vector-field figures. Labels: `configs/vis30k_task_labels.yaml` (by eye, one rater; definitions in `src/similarity/task_alignment.py`). Each vector-field figure queries the rest of the pool, figures from its own paper excluded. P@5 = share of the top 5 neighbours that support the same task (over the queries that support it); chance = share of the candidates that do; lift = P@5 / chance. Brackets are 95% intervals from resampling papers (2000 draws), since figures of one paper are not independent queries.

## Task support in the pool

| Task | Vector-field figures supporting it |
|---|---|
| Critical point | 44 of 259 |
| Advection | 141 of 259 |
| Swirl | 108 of 259 |
| Speed (keyed) | 36 of 259 |
| 3D depth cues | 228 of 259 |

## Do neighbours support the same tasks?

| Measure | Queries (papers) | Chance | DINOv2 P@5 [95% CI] | SigLIP 2 P@5 [95% CI] | Hybrid (0.5) P@5 [95% CI] |
|---|---|---|---|---|---|
| Critical point | 44 (30) | 0.12 | 0.35 [0.27, 0.45] | 0.29 [0.23, 0.36] | 0.39 [0.30, 0.50] |
| Advection | 141 (64) | 0.38 | 0.59 [0.52, 0.64] | 0.55 [0.50, 0.61] | 0.57 [0.51, 0.62] |
| Swirl | 108 (55) | 0.29 | 0.53 [0.48, 0.59] | 0.43 [0.36, 0.50] | 0.53 [0.48, 0.58] |
| Speed (keyed) | 36 (21) | 0.09 | 0.11 [0.05, 0.18] | 0.31 [0.25, 0.38] | 0.18 [0.10, 0.27] |
| 3D depth cues | 228 (89) | 0.62 | 0.74 [0.69, 0.78] | 0.72 [0.68, 0.77] | 0.74 [0.70, 0.79] |
| Task profile (Jaccard) | 259 (105) | 0.33 | 0.46 [0.43, 0.49] | 0.46 [0.43, 0.49] | 0.47 [0.44, 0.50] |
| Same encoding | 259 (105) | 0.13 | 0.26 [0.23, 0.30] | 0.25 [0.22, 0.29] | 0.28 [0.25, 0.32] |
| Neighbour is a vector field | 259 (105) | 0.70 | 0.79 [0.76, 0.82] | 0.78 [0.74, 0.82] | 0.80 [0.76, 0.83] |

## Encoders compared with DINOv2 (paired, same queries)

| Measure | SigLIP 2 − DINOv2 [95% CI] | Hybrid (0.5) − DINOv2 [95% CI] |
|---|---|---|
| Critical point | -0.06 [-0.15, +0.02] | +0.04 [-0.01, +0.08] |
| Advection | -0.03 [-0.10, +0.03] | -0.02 [-0.06, +0.02] |
| Swirl | -0.10 [-0.18, -0.02] * | -0.00 [-0.05, +0.04] |
| Speed (keyed) | +0.20 [+0.10, +0.30] * | +0.07 [+0.02, +0.12] * |
| 3D depth cues | -0.01 [-0.06, +0.03] | +0.01 [-0.02, +0.03] |
| Task profile (Jaccard) | -0.00 [-0.03, +0.02] | +0.01 [-0.01, +0.03] |
| Same encoding | -0.01 [-0.05, +0.03] | +0.02 [+0.00, +0.04] * |
| Neighbour is a vector field | -0.01 [-0.04, +0.03] | +0.01 [-0.01, +0.03] |

_* = the interval excludes 0._

## Encodings in the pool

| Encoding | Vector-field figures |
|---|---|
| mixed | 76 |
| lines | 66 |
| surface | 36 |
| glyphs | 32 |
| tubes | 18 |
| texture | 17 |
| volume | 8 |
| other | 6 |

## Caveats

* One rater, who also chose the rubric; a second rater on a subset would give agreement.
* The pool is the curation pool, already enriched for 3D flow figures by text search and VIS30K's 3D label, so chance is high for depth and for "neighbour is a vector field", and lifts there are small by construction.
* Speed counts only keyed colour or magnitude-scaled glyphs, so it rewards figures with legends: an encoder that reads text can match on the key itself.
