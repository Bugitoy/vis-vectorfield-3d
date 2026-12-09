# What decides whether a 3D flow figure survives image-to-3D reconstruction?

*Lefika Moalosi · Prof. Jian Chen's lab, The Ohio State University · December 2026 · status: Pass 2 in progress*

## Summary

**Research question.** Which properties of a 3D flow figure (its encoding, its depth cues, its clutter, and how many views it shows) decide whether an image-to-3D model can recover the 3D structure that a viewer's tasks depend on?

The subject is the figure, not the generator. That generators fail out of distribution is already known: flat-coloured illustrations come back "abnormally thin" (Cong et al., 2025), and single medical slices collapse to near-planar shapes (Luo et al., 2026). Neither study varies the figure's cues in a controlled way. Flow figures differ in exactly those cues, so a controlled study can ask which ones matter.

**Setup.** Four generators (Tripo v3, Meshy 7.5, TRELLIS.2, Hunyuan3D-2.1) rebuilt synthetic VTK scenes, whose true 3D geometry is known, and real IEEE VIS figures. Each reconstruction is aligned to the ground truth and scored with:
* geometry measures: thickness, surface bloat, piece count and voxel IoU;
* calibrated probes of speed and depth order;
* a Pass / Degraded / Broken rating for each of the five viewer tasks of Forsberg, Chen and Laidlaw (2009), plus a depth/occlusion check.

**Answer so far:**

1. **The figure matters more than the model.** Over the 12 synthetic scenes that Tripo and Meshy both ran, the scene explains 65% of the variance in task scores and the model 7%. The remaining 28% is scene × model interaction plus noise. Log thickness splits 65% scene, 16% model.
2. **Encoding.** Glyph lattices and thin lines come back flat; tubes, ribbons and surfaces keep their depth. On the depth check across single-view runs:

   | Encoding | Pass / Degraded / Broken |
   |---|---|
   | Tubes, ribbons, surfaces | 5 / 6 / 1 (of 12) |
   | Thin lines | 0 / 3 / 3 (of 6) |
   | Glyphs | 0 / 1 / 3 (of 4) |

   Holding the field fixed, the Burgers vortex keeps its depth as a stream surface for both models and loses it as cone glyphs for both.
3. **Depth cues.** Turning the lighting off thins the reconstruction. Tripo was run on four lit/flat pairs, and all four flat runs came back thinner. On the arrow glyphs, the effect is larger than the seed-to-seed spread: every flat seed came back thinner than every lit seed (0.18–0.49× vs. 0.57–0.75×).
4. **Clutter.** Clutter hurts thin lines, not tubes. Tripo rebuilt a paper frame, colour bar and label as solids, and the saddle-node lines inside them flattened from 1.00× to 0.34×. With the clutter removed they came back at 1.02×, and the tasks recovered. On real figures, bounding boxes became box shells and solid blocks.
5. **Views.** Extra views help where information is missing, not where the model is biased. With four input views, Tripo went from 22 / 26 / 2 to 40 / 10 / 0 (Pass / Degraded / Broken) over 50 cells. Meshy still flattened the glyphs (0.09× arrows, 0.03× cones).
6. **Standard shape metrics** (Chamfer distance after ICP) rank runs as well as our measures. They are blind to two failures that matter for tasks, though: fused tubes, and depth mirrored on symmetric fields.

Only 2 of 40 single-view runs kept every applicable task: Meshy's spiral saddle and stream surface, both tube or surface encodings. The figure's design decides most of what survives, which makes this a question about figures as much as about models.

---

## 1. The study through the nested model

Munzner's nested model (2009) separates four levels of a visualization design. Each level has its own threat to validity, and each needs validation that fits it. This study does not design a visualization. It evaluates a *transformation* of one, from a published 2D figure into a 3D model. The four levels still map cleanly, and they make plain what the evidence does and does not cover.

| Level | In this study | Threat | Validation done | Not done |
|---|---|---|---|---|
| **Domain situation** | A reader, or a lab like ours, has a published 3D flow figure and wants a 3D model of it: to inspect it from new viewpoints, reuse it, or study it | *Wrong problem*: nobody needs 3D models of figures | Motivated by the lab's interest in figures as research objects; VIS30K shows how common 3D flow figures are (1,788 flow-paper figures, 2,131 labelled 3D) | No interviews with or observation of target users |
| **Data/task abstraction** | Data: 3D curves, tubes, glyphs and surfaces drawn from a vector field. Tasks: critical-point detection and classification, advection, swirl and speed comparison (Forsberg, Chen & Laidlaw, 2009), plus depth/occlusion. "Recoverable" = the task is answerable from rotated views | *Wrong abstraction*: these tasks are not what readers do with a figure | The tasks come from a published user study of 3D flow visualization; each task's text is written against the field's ground truth (`data/synthetic_gt/*/tasks_gt.json`) | No check that readers of *these* figures do these tasks; one rater applied the rubric |
| **Encoding / idiom** | The figure's design choices are the independent variables: encoding (lines, tubes, ribbons, surface, glyphs), shading (lit vs. flat), clutter (box, axes, colour bar, label) and the number of input views | *Ineffective encoding*: a choice that does not survive reconstruction | Controlled synthetic variants: the same field in two encodings, the same render lit vs. flat, and the same scene with and without clutter, each scored against one ground truth | Real-figure variants beyond cleaning; no human judgment of the reconstructions' readability |
| **Algorithm** | The generators, plus our alignment, metrics and probes | *Wrong or incorrect algorithm*: here, mostly *mismeasurement* | Aligner self-tests recover 0.0° on every ground truth; the metrics are calibrated on ground-truth copies with known damage; seed spread; Chamfer/F-score as a second opinion | Hunyuan3D and TRELLIS.2 ran only the pilot scenes |

Most of the validation sits at the two inner levels: quantitative image analysis and quantitative metrics, which Lam et al. (2012) call *algorithm performance*. The study has no *user performance* or *user experience* evaluation. The rubric stands in for a reader. The probes are calibrated against a pose error a reader would not notice, but no person read a reconstruction. That is the main limit of this work, and it is the obvious next study (§8).

The results also read as **guidelines** in the sense of Meyer et al.'s nested blocks and guidelines model (2015): statements that link a block at one level to a block at another. For example: *"Tube encodings keep depth through single-image reconstruction; glyph lattices do not."* That one links an encoding block to the depth task and holds for both models tested. §3 lists the candidates, with the evidence behind each.

## 2. Setup

**Figures.**
* **Synthetic.** 17 VTK scenes drawn from analytic fields: a source-sink dipole, a swirling vortex, a Burgers vortex, a saddle with a node, a spiral saddle, a Lorenz attractor and a stent flow. The encoding pairs and the 3 × 3 encoding grid draw one field several ways, and two scenes have paper clutter added. Each scene has a watertight ground-truth mesh, a front-view input render and task text checked against the field. 14 have been reconstructed so far.
* **Real.** 20 IEEE VIS figures chosen from VIS30K (`configs/real_figures.yaml`); 2 have been reconstructed (the pilot).

**Generators.** Each run uses one input image unless stated otherwise:
* Tripo v3: seed 42 (seeds 43 and 44 for the spread);
* Meshy 7.5: run 1 (runs 2 and 3 for the spread);
* TRELLIS.2 and Hunyuan3D-2.1: Hugging Face Spaces, pilot scenes only.

**Alignment.** Generators output meshes in arbitrary frames. Each synthetic mesh is registered to its ground truth by 3D voxel IoU over rotations. Near-ties are broken by front-view registration (silhouette coverage and coarse colour layout), so the input view faces the camera; reliefs are made to face it too. Real-figure meshes are aligned to the input with DINOv2 over 24 rotations plus a fine sweep. Ambiguous poses were checked by eye and overridden where wrong, with the reason recorded (`configs/alignment_overrides.json`).

**Measures:**
* **Thickness vs. GT:** the ratio of shortest to longest principal extent, relative to the ground truth. Below 0.35× counts as a relief.
* **Surface bloat, piece count, voxel IoU.**
* **Speed and depth probes:** "is A faster / closer than B?" asked for many point pairs, scored against the ground truth in the front and rotated views. The pass bar is a perfect copy posed 10° off.
* **Task rating:** Pass = answerable from rotated views; Degraded = answerable only from the front view, or only in part; Broken = unanswerable or misleading. Visual cells were judged by one rater, with a reason for each (`configs/task_judgments.yaml`).

## 3. Results by figure property

![Thickness of each single-view reconstruction relative to its ground truth](results/charts/thickness_by_scene.png)

### 3.1 Encoding

The clearest effect is encoding. Thin lines and glyphs lose depth; tubes, ribbons and surfaces mostly keep it (depth-check counts in the Summary).

The three pairs below draw the same field in the same pose. Counts are Pass / Degraded / Broken over each case's applicable tasks.

| Field | Model | Encoding A | P/D/B | Depth | Encoding B | P/D/B | Depth |
|---|---|---|---|---|---|---|---|
| Dipole | Tripo v3 | arrow glyphs | 2/4/0 | Degraded | streamtubes | 5/1/0 | Pass |
| Dipole | Meshy 7.5 | arrow glyphs | 0/5/1 | Broken | streamtubes | 0/5/1 | Broken |
| Swirl vortex | Tripo v3 | tubes | 2/2/0 | Degraded | ribbons | 1/3/0 | Degraded |
| Swirl vortex | Meshy 7.5 | tubes | 1/3/0 | Degraded | ribbons | 1/3/0 | Degraded |
| Burgers vortex | Tripo v3 | stream surface | 2/2/0 | Pass | cone glyphs | 0/3/1 | Broken |
| Burgers vortex | Meshy 7.5 | stream surface | 4/0/0 | Pass | cone glyphs | 0/3/1 | Broken |

* **Glyph lattices.** These flatten into one layer: the 343 cones on 7 depth layers come back at 0.12× (Tripo) and 0.04× (Meshy). Arrow heads also come back garbled (TRELLIS.2 builds rings and knobs), which breaks direction-dependent tasks.
* **Thin lines vs. tubes on one field.** With Tripo, this is model- and field-dependent. Dipole lines came back at 0.60× vs. tubes at 0.83×, and depth fell from Pass to Degraded. Swirl lines and tubes came back at about the same thickness (0.95× vs. 0.97×). Meshy flattened thin lines to 0.03–0.04× (saddle-node lines, Lorenz).
* **Candidate guideline:** *for single-image reconstruction, draw flow as tubes or surfaces rather than glyph lattices.* This holds for both models on both glyph fields. Thin lines are model-dependent.

### 3.2 Depth cues (shading)

The same render was made with lighting off, on the same camera and ground truth, so shading is the only thing that changes. Tripo ran four cells.

| Cell | Thickness, lit → flat |
|---|---|
| Dipole tubes | 0.83× → 0.61× (depth Pass → Degraded) |
| Arrow glyphs | 0.75× → 0.49× (depth Degraded → Broken) |
| Swirl tubes | 0.97× → 0.93× |
| Cone glyphs | 0.12× → 0.04× (relief either way) |

On the arrows, three flat seeds and three lit seeds were run:
* **Thickness.** Flat came back at 0.49 / 0.43 / 0.18× and lit at 0.75 / 0.73 / 0.57×, so every flat seed is below every lit seed. That is the strongest result three runs per condition allow (exact one-sided rank-sum p = 1/20).
* **Depth order in rotated views.** The two conditions separate the same way: flat 0.33–0.35, lit 0.38–0.49.
* **Depth order in the front view.** The ranges overlap. A flat render still lets the model order glyphs in the image plane, but it cannot build depth that holds up under rotation.

This matches the cue-starvation account of Luo et al. (2026) and Cong et al.'s (2025) observation about flat-coloured art, here with the cue varied on its own. It is one cell and one model, so it supports a hypothesis, not a general claim.

### 3.3 Clutter

The cluttered inputs add a box outline, axes, a colour bar and a panel label to the same render; the ground truth is unchanged. Re-running with the clutter removed, on the same pulled-back camera, separates the effect of the clutter from that of the smaller framing.

| Tripo v3, saddle-node lines | Thickness | P/D/B |
|---|---|---|
| Clean input | 1.00× | 4/2/0 |
| Cluttered input | 0.34× (frame, colour bar and label rebuilt as solids; bloat 1.96×) | 0/5/1 |
| Clutter removed | 1.02× | 4/2/0 |

* **The clutter caused it, not the framing.** The cluttered swirl-vortex tubes changed no task cell for either model. Meshy ignored the clutter but flattened the lines in all three conditions.
* **Real figures fail the same way.** The 2010 figure's bounding-box outline became a box shell (Tripo) and a solid block (Meshy). The 2009 figure's wall panels became a textured cube (TRELLIS.2).
  * Cleaning the input (`src/data/clean_figure.py`) removed the rebuilt clutter for Tripo, Meshy and TRELLIS.2. For Meshy on the 2010 figure, DINOv2 similarity to the input rose from 0.26 to 0.81.
  * Cleaning did not restore depth: Meshy's cleaned 2010 run is 0.02× thick.
* **Candidate guideline:** *remove frames and colour bars before reconstructing figures drawn with thin lines.*

### 3.4 Number of views

The input was four ground-truth renders (front, left, back, right). Rotated views were scored only on the 45° and top views, which no run saw.

| Model | Scenes | One image P/D/B | Four views P/D/B | Depth Pass |
|---|---|---|---|---|
| Tripo v3 | 10 | 22/26/2 | 40/10/0 | 3 → 8 of 10 |
| Meshy 7.5 | 10 | 12/33/5 | 16/30/4 | 2 → 3 of 10 |

* **Tripo.** Every scene came back about as thick as the ground truth (0.96–1.15×). The Lorenz and saddle-node lines and the cone lattice became 3D, but the cones were scrambled (454 pieces).
* **Meshy.** It ignored the side and back views on the flattest cases (cone glyphs 0.03×, Lorenz 0.05×, arrows 0.09×), while the dipole streamtubes became 3D (0.34× → 0.85×).

So more views fix missing information for a model that uses them, not a model's bias toward reliefs.

![Viewer-task outcomes, one input view vs. four](results/charts/multiview_tasks.png)

### 3.5 Figure vs. model

The scene explains about two thirds of the variance in task scores and thickness (Summary, point 1). The interaction term is real, though: part of the answer is model-specific.

| Generator | Model-specific failure |
|---|---|
| Meshy | Reliefs on glyphs, even with four views |
| TRELLIS.2 | Shatters geometry: 1,897 pieces on the vortex, 113–215 on the cleaned real figures |
| Hunyuan3D-2.1 | Its background removal erased the arrows entirely: thickness 0.10×, back to 0.76× with removal off |
| Hunyuan3D-2.1 | Built the swirl vortex with its depth reversed (front-view depth order 0.27) |

Pass/Degraded/Broken counts per model on the pilot cases and the nine Pass 2 scenes are in the chart below. Totals over every case each model ran:

| Model | Cases | Pass / Degraded / Broken |
|---|---|---|
| Tripo v3 | 16 | 30 / 41 / 4 |
| Meshy 7.5 | 14 | 13 / 43 / 9 |
| TRELLIS.2 | 5 | 2 / 9 / 8 |
| Hunyuan3D-2.1 | 5 | 3 / 5 / 11 |

Only 2 of the 40 single-view runs pass every applicable task of their case (Meshy on the spiral saddle and the stream surface). On the swirl vortex, every single-view reconstruction orders point depths in rotated views at about chance (≈0.55, vs. 0.78 for a perfect copy posed 10° off). The depth is guessed, not recovered.

![Viewer-task outcomes per model](results/charts/task_outcomes.png)

## 4. Which failures break which tasks

Over 60 synthetic runs (`results/failure_task_impact.md`), each run is tagged with the failures its measurements show, and each task's outcomes are counted per failure:
* **With none of the measured failures (22 runs),** the visually judged tasks nearly always pass (CP detection 12/0/0, swirl 22/0/0). Speed and depth are what still degrade (10/12/0 and 12/9/1). Even a good single-view reconstruction leaves quantitative 3D reading unreliable.
* **A relief drops every task to front-only.** The speed probe, which no failure threshold sets, falls to 0/15/2.
* **Fused tubes hurt critical-point tasks less than reliefs do** (4/8/0), and leave swirl mostly readable (15/11/0).
* **A reversed depth is the most damaging failure** (speed 0/1/3, CP classification 0/1/2), but only four runs show it.

Several of these links hold by construction, because the rubric uses the same measurement. The table marks them; only the unmarked cells count as findings.

![Failure modes against viewer tasks](results/charts/failure_task_heatmap.png)

## 5. Do standard shape metrics see these failures?

Chamfer distance and F-score after ICP are the usual reconstruction scores. Within a case, across 21 pairs of runs with different task scores:

| Measure | Pairs that rank runs the way the tasks do |
|---|---|
| ICP-Chamfer | 19 of 21 |
| Voxel IoU | 18 of 21 |
| Thickness | 18 of 21 |
| DINOv2 front-to-novel appearance drop | 12 of 21 |

So Chamfer ranks runs about as well as this benchmark's own measures, and appearance similarity is a poor proxy for 3D structure.

The calibration on damaged ground-truth copies shows what Chamfer cannot see (`results/geometry_secondary_full.md`):
* **Fused, thickened tubes.** A thickened copy scores as well as a harmless 10° pose error on 7 of 12 scenes. After ICP, it scores at least as well as 18 of 30 real single-view runs.
* **Depth mirrors.** In the evaluation pose a mirror scores badly. After ICP, a mirror of a symmetric field is just a rotation: on the arrows, Chamfer falls from 0.121 to 0.004, which is the sampling floor. Only the input-view frame reveals that depth was reversed.
* **Reliefs stay visible, even after ICP.** An ICP-registered relief never beats a run that keeps depth (0 of 18).
* **ICP abandons the reader's viewpoint.** It turns 12 of 30 runs more than 30° away from the input view to reach its lowest Chamfer.

For figures, the reader's viewpoint is part of the ground truth. A task-based benchmark needs a pose tied to the input view.

## 6. Finding figures: similarity search

The third part asks whether learned image embeddings can find figures that share the properties above. It searches all 35,093 VIS30K figures with DINOv2 and SigLIP 2, excluding each query's own paper:
* **Same encoding label:** P@5 is 0.55 (DINOv2), 0.58 (SigLIP 2) and 0.60 (hybrid at α = 0.5), against a chance level of 0.20.
* **Flow papers:** SigLIP 2 finds them better (0.24 vs. 0.19, chance 0.05). That label is keyword-derived and noisy.

**Similarity vs. viewer tasks.** 367 figures from the curation pool were labelled for the tasks a viewer could attempt; 259 of them are vector-field figures. Neighbours share tasks well above chance: task-profile Jaccard 0.46–0.47 vs. 0.33. The two encoders split by task:
* DINOv2 finds swirl better: 0.53 vs. 0.43; paired difference −0.10 [−0.18, −0.02], with intervals from resampling papers.
* SigLIP 2 finds keyed speed better: 0.31 vs. 0.11, paired difference +0.20 [+0.10, +0.30]. It plausibly does this by reading the colour key's text.
* The hybrid sits between them on speed and matches DINOv2 elsewhere, so it is the safe default for task-aware figure search.

![Do search neighbours support the same viewer tasks?](results/charts/similarity_task_alignment.png)

## 7. Threats to validity and limitations

* **One rater.** The same person set the rubric and judged the visual task cells and the VIS30K task labels. A second rater on a subset would give an agreement figure.
* **Small samples.** Most cells have one run per model. The seed brackets (`results/figure_task_matrix_full.md`) show which levels change between seeds. The shading result rests on one cell and one model.
* **Two real figures.** Only the pilot's two real figures have been reconstructed, so the real-figure findings are anecdotes. The other 18 curated figures need paid runs.
* **Two models at scale.** TRELLIS.2 and Hunyuan3D-2.1 ran only the pilot scenes.
* **Rubric refined after seeing results.** One rubric change was made after seeing results: the depth-reversal cut (Dec 8). It is disclosed in the task matrix. Three runs moved from Broken to Degraded; no headline number changed.
* **Probe limits.** The depth probe cannot tell some lattices from their mirror image (cone glyphs, swirl arrows, Burgers tubes). There, depth is decided by thickness.
* **No users.** Task levels are a proxy for what a reader could do. The study has not measured what readers actually do.

## 8. Next steps

1. **Close the open cells cheaply.**
   * Meshy runs of the shading grid, to see whether the shading effect holds for a second model.
   * The remaining grid cells: Burgers lines and tubes, swirl arrows.
   * Reconstructions of the 18 remaining real figures, so the task matrix covers real figures.

   All of these need generator credits.
2. **Add depth cues instead of removing clutter.** Cong et al.'s depth-conditioned proxy image is a cheap baseline. If adding shading or halos to a flat figure restores thickness, the cue account gains a constructive test.
3. **Multi-view conditioning and topology-aware lifting (Pass 3).** Tripo with four views shows that the information, not only the model, limits recovery. A reconstruction that fits 3D curves to the figure (analysis by synthesis) could keep tubes separate and depth consistent by construction.
4. **A user study.** Do the cues that help people read a 3D flow figure also help machines recover it? That needs readers performing the Forsberg–Chen–Laidlaw tasks on the original figures and on their reconstructions. It is the missing validation at the abstraction and domain levels of §1.

## Reproducing

Every number above comes from a script in `src/` and a table in `results/`. The commands are in the [README](README.md#reproducing-the-pilot). The interactive explorer (`uv run python app/demo.py`) shows every reconstruction aligned with its ground truth, the task matrix, and the figure search.

## References

* Cong et al. *Art3D: Training-Free 3D Generation from Flat-Colored Illustration.* arXiv:2504.10466, 2025.
* Forsberg, A., Chen, J. and Laidlaw, D. H. *Comparing 3D Vector Field Visualization Methods: A User Study.* IEEE TVCG 15(6), 2009.
* Lam, H., Bertini, E., Isenberg, P., Plaisant, C. and Carpendale, S. *Empirical Studies in Information Visualization: Seven Scenarios.* IEEE TVCG 18(9), 2012.
* Luo et al. *Single Slice-to-3D Reconstruction in Medical Imaging and Natural Objects.* arXiv:2602.09407v2, 2026.
* Meyer, M., Sedlmair, M., Quinan, P. S. and Munzner, T. *The Nested Blocks and Guidelines Model.* Information Visualization 14(3), 2015.
* Munzner, T. *A Nested Model for Visualization Design and Validation.* IEEE TVCG 15(6), 2009.
* Sedlmair, M., Meyer, M. and Munzner, T. *Design Study Methodology: Reflections from the Trenches and the Stacks.* IEEE TVCG 18(12), 2012.
* Chen, J. et al. VIS30K: a collection of figures and tables from IEEE Visualization conference publications. IEEE TVCG 27(9), 2021.
