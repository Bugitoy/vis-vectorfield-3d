# vis-vectorfield-3d

Can image-to-3D generators turn a published 3D vector-field figure into a 3D model a viewer can still read?

This repository benchmarks four generators (Tripo v3, Meshy 7.5, TRELLIS.2, Hunyuan3D-2.1) on figures of 3D vector fields. It has three parts:

1. **Reconstruction benchmark.** Each generator rebuilds synthetic VTK scenes, where the true 3D geometry is known, and real figures from the [VIS30K](https://github.com/VisImageNavigator) collection of IEEE VIS paper figures. Each reconstruction is aligned to the ground truth, rendered from unseen viewpoints and scored for flattening, fusing, fragmentation and drift in appearance.
2. **Viewer-task preservation.** For each reconstruction, which of the five tasks from Forsberg, Chen & Laidlaw (*Comparing 3D Vector Field Visualization Methods: A User Study*, IEEE TVCG 15(6), 2009) can still be answered, plus a separate 3D depth/occlusion check.
3. **Similarity search.** DINOv2 and SigLIP 2 embeddings to find vector-field figures in VIS30K by image, text or both.

**Status:** pilot (Pass 1) complete: three synthetic scenes and two real figures, with run-to-run spread, multi-view input, cleaned input and generator-setting experiments. Pass 2 has started. The similarity search now covers all 35,093 VIS30K figures, and 20 real 3D vector-field figures have been chosen for the full benchmark ([`configs/real_figures.yaml`](configs/real_figures.yaml)). The synthetic suite has grown to 17 scenes ([`src/benchmark/vector_fields.py`](src/benchmark/vector_fields.py)):
* three fields (a dipole, a swirling vortex and a Burgers vortex), each drawn as thin lines, tubes and glyphs, plus stream ribbons and a stream surface. Each input of that 3 × 3 grid also has a flat-shaded copy (lighting off) on the same ground truth, so shading can be tested on its own. So far Tripo has run the lit dipole and swirl-vortex lines and the flat copies of four cells that already had lit runs (the flat arrows at three seeds);
* critical points;
* thin-line scenes;
* two copies of earlier scenes whose input images add paper-figure clutter (box, axes, colour bar, panel label).

The generator runners take `--set full` to run all 37 cases.

## Pilot findings

* **No generator keeps a figure fully readable from a single image.** Over the applicable task cells of the single-view baseline, Tripo v3 passes 6 of 19, Hunyuan3D-2.1 3, TRELLIS.2 2 and Meshy 7.5 1. No single-view run passes the speed-comparison probe.
* **Depth is guessed, not recovered.** Rotated views of every single-view vortex order point depths about as well as chance (≈0.55, vs 0.78 for a perfect copy posed 10° off), and Hunyuan3D-2.1 builds the vortex with its depth reversed.
* **The failure depends on the model.** Meshy flattens arrow glyphs into a relief, even with four input views; TRELLIS.2 shatters geometry into fragments (113–215 pieces on the cleaned real figures); Hunyuan3D-2.1's background removal erases the arrows entirely (turning it off brings them back).
* **Multi-view input helps Tripo most.** With four ground-truth views, Tripo's voxel IoU on the arrow scene doubles (0.23 → 0.46) and its unseen-view similarity rises on every scene.
* **Figure clutter gets rebuilt as geometry.** Bounding boxes and wall panels in real figures become box shells, blank boxes or cubes; cleaning the input fixes this for Tripo, Meshy and TRELLIS.2.

## Results

* [`REPORT.md`](REPORT.md): the research report. It answers the research question by figure property (encoding, depth cues, clutter, views), reviews the study's validity with Munzner's nested model, and lists limitations and next steps.
* [`results/3d_eval_metrics.csv`](results/3d_eval_metrics.csv): per-reconstruction metrics (alignment, thickness, bloat, pieces, voxel IoU, DINOv2/SigLIP 2 similarity per view).
* [`results/3d_eval_full.csv`](results/3d_eval_full.csv): the same metrics on the Pass 2 benchmark, for the cases reconstructed so far (the first 12 synthetic scenes with Tripo and Meshy, plus two of the new line scenes with Tripo; the pilot cases with all four generators).
* [`results/ablations/step1_3b_summary.md`](results/ablations/step1_3b_summary.md): run-to-run spread, multi-view vs. single-view, cleaned vs. raw input, generator settings (pilot cases).
* [`results/figure_task_matrix.md`](results/figure_task_matrix.md): task-by-task Pass / Degraded / Broken tables, what changes the outcome, and which failure modes break which tasks. Per-cell evidence is in [`figure_task_matrix.csv`](results/figure_task_matrix.csv).
* [`results/figure_task_matrix_full.md`](results/figure_task_matrix_full.md): the same tables for the Pass 2 benchmark (the first 12 synthetic scenes with Tripo and Meshy, and two new line scenes with Tripo, so far), plus the same field drawn in two encodings, cluttered vs. clean inputs, four input views vs. one (10 scenes, Tripo and Meshy), the cluttered inputs with the clutter left out, and the encoding × shading grid (lines, tubes and glyphs, lit and flat). Per-cell evidence is in [`figure_task_matrix_full.csv`](results/figure_task_matrix_full.csv); the flat runs' metrics are in [`results/ablations/3d_eval_flat.csv`](results/ablations/3d_eval_flat.csv).
* [`results/geometry_secondary_full.md`](results/geometry_secondary_full.md): the classic shape scores (Chamfer distance and F-score, after ICP and in the evaluation's pose) next to this benchmark's metrics and the task outcomes, with a calibration on copies of the ground truth whose task impact is known (pose error, relief, depth mirror, thickened tubes, convex hull). Per-run scores are in [`geometry_secondary_full.csv`](results/geometry_secondary_full.csv); the pilot runs, including the Step 1.3b variants, are in [`geometry_secondary.md`](results/geometry_secondary.md).
* [`results/failure_task_impact.md`](results/failure_task_impact.md): which measured failures (relief, fused or shattered tubes, bloat, reversed depth, lost colour) go with which broken viewer tasks, over every synthetic run in the Pass 2 task matrix, as a table and a heatmap ([`failure_task_heatmap.png`](results/charts/failure_task_heatmap.png)). Cells that the task rubric sets from the same measurement are marked, so they are not read as findings.
* [`results/charts/`](results/charts/): comparison charts drawn from the tables above. They show task outcomes per model ([`task_outcomes.png`](results/charts/task_outcomes.png)), thickness vs. the ground truth per scene ([`thickness_by_scene.png`](results/charts/thickness_by_scene.png)), four input views vs. one in shape ([`multiview_vs_single.png`](results/charts/multiview_vs_single.png)) and in task outcomes ([`multiview_tasks.png`](results/charts/multiview_tasks.png)), and cleaned vs. raw real figures ([`cleaned_vs_raw.png`](results/charts/cleaned_vs_raw.png)).
* [`results/similarity_eval_full.md`](results/similarity_eval_full.md): how well DINOv2, SigLIP 2 and their weighted mix find figures with the same encoding, the same 2D/3D type or from a flow paper. Scores are P@5 and mAP against chance, broken down by label, 2D/3D and venue, with a sweep of the mixing weight. The 1,000-figure pilot is in [`similarity_eval_pilot.md`](results/similarity_eval_pilot.md).
* [`results/similarity_task_alignment.md`](results/similarity_task_alignment.md): whether DINOv2 and SigLIP 2 neighbours support the same viewer tasks as the query figure, over the 367 figures of the real-figure curation pool (259 of them vector-field figures), each labelled for the tasks a viewer could attempt ([`configs/vis30k_task_labels.yaml`](configs/vis30k_task_labels.yaml)). P@5 per task against chance, with 95% intervals from resampling papers, and a chart ([`similarity_task_alignment.png`](results/charts/similarity_task_alignment.png)).
* [`results/vis30k_label_audit.json`](results/vis30k_label_audit.json): VIS30K label coverage.

## Repository layout

| Path | Contents |
|---|---|
| `src/data/` | VIS30K label audit, image download, real-figure curation, figure cleaning |
| `src/similarity/` | DINOv2 / SigLIP 2 embeddings, search and retrieval benchmark |
| `src/benchmark/` | Analytic vector fields, VTK ground-truth meshes and input renders |
| `src/reconstruct/` | Generator runners (Tripo and Meshy APIs; TRELLIS.2 and Hunyuan3D via Hugging Face Spaces), mesh checks |
| `src/eval/` | Alignment, multi-view rendering, blob/pancake metrics, evaluation, ablation summaries, gallery export |
| `src/tasks/` | Calibrated speed/depth probes and the viewer-task table |
| `configs/` | Benchmark settings, manual alignment overrides and visual task judgments, each with its reason |
| `results/` | Tables, and the gallery images shown below |
| `app/` | The interactive explorer (local web app; see below) |

`data/` (VIS30K images, ground-truth meshes, reconstructions) is not tracked; the scripts below rebuild it.

## Setup

Requires Python 3.12, [uv](https://docs.astral.sh/uv/) and an NVIDIA GPU (PyTorch is installed from the CUDA 13.2 wheel index).

```sh
uv sync
uv run python -m src.check_env
```

The generator runners read keys from a `.env` file in the repository root: `TRIPO_API_KEY`, `MESHY_API_KEY` and `HF_TOKEN`. Tripo and Meshy runs cost credits.

## Reproducing the pilot

```sh
# VIS30K audit, sample and similarity search
uv run python -m src.data.audit_vis30k
uv run python -m src.data.download_vis30k --sample 1000
uv run python -m src.similarity.extract_embeddings --manifest data/vis30k/manifest_pilot.parquet --tag pilot
uv run python -m src.similarity.search --pilot-eval
uv run python -m src.similarity.eval_similarity --tag pilot

# Ground truth and reconstructions
uv run python -m src.benchmark.generate_gt
uv run python -m src.reconstruct.run_tripo
uv run python -m src.reconstruct.run_meshy
uv run python -m src.reconstruct.run_trellis2
uv run python -m src.reconstruct.run_hunyuan3d
uv run python -m src.reconstruct.verify_meshes

# Evaluation, Step 1.3b summary, viewer tasks, gallery
uv run python -m src.eval.evaluate_3d
uv run python -m src.eval.summarize_ablations
uv run python -m src.tasks.task_probes --calibrate
uv run python -m src.tasks.task_probes
uv run python -m src.tasks.taxonomy
uv run python -m src.eval.geometry_secondary
uv run python -m src.eval.export_gallery

# Pass 2: full VIS30K index (~23 GB), similarity benchmark, real-figure curation
uv run python -m src.data.download_vis30k --all
uv run python -m src.similarity.extract_embeddings --manifest data/vis30k/manifest_full.parquet --tag full
uv run python -m src.similarity.eval_similarity --tag full --include-same-paper
uv run python -m src.data.curate_real_figures rank --tag full
uv run python -m src.data.curate_real_figures export --tag full
# Step 2.3: similarity vs. viewer tasks on the curation pool (labels: configs/vis30k_task_labels.yaml)
uv run python -m src.similarity.task_alignment sheets   # contact sheets to label from (gitignored)
uv run python -m src.similarity.task_alignment score

# Pass 2: reconstruction benchmark (17 synthetic scenes + 20 real figures; cases without meshes are skipped)
uv run python -m src.reconstruct.run_tripo --run --set full
uv run python -m src.reconstruct.run_meshy --set full
uv run python -m src.reconstruct.verify_meshes --set full
uv run python -m src.eval.evaluate_3d --set full
uv run python -m src.tasks.task_probes --set full --calibrate
uv run python -m src.tasks.task_probes --set full
uv run python -m src.tasks.taxonomy --set full
uv run python -m src.eval.geometry_secondary --set full
uv run python -m src.eval.plot_comparisons
uv run python -m src.tasks.failure_impact          # Step 2.3: failure modes -> tasks heatmap

# Pass 2 variants: four input views (GT renders) and the cluttered scenes with the clutter left out.
# Run before task_probes / taxonomy --set full, which score them next to the single-view runs.
uv run python -m src.benchmark.render_multiview_inputs --set full
uv run python -m src.reconstruct.run_tripo --run --set full --views-dir data/ablations/multiview_inputs --swap-left-right --out-dir data/ablations/multiview/tripo
uv run python -m src.reconstruct.run_meshy --set full --views-dir data/ablations/multiview_inputs --out-dir data/ablations/multiview/meshy
uv run python -m src.eval.evaluate_3d --set full --runs tripo_mv=data/ablations/multiview/tripo meshy_mv=data/ablations/multiview/meshy --tag multiview
# input_front_noclutter.png of each cluttered scene, copied to data/ablations/noclutter_inputs/<case_id>.png
uv run python -m src.reconstruct.run_tripo --run --set full --case syn_swirl_vortex_clutter,syn_saddle_node_lines_clutter --input-dir data/ablations/noclutter_inputs --out-dir data/ablations/noclutter/tripo
uv run python -m src.reconstruct.run_meshy --set full --case syn_swirl_vortex_clutter,syn_saddle_node_lines_clutter --input-dir data/ablations/noclutter_inputs --out-dir data/ablations/noclutter/meshy
uv run python -m src.eval.evaluate_3d --set full --cases syn_swirl_vortex_clutter,syn_saddle_node_lines_clutter --runs tripo_noclutter=data/ablations/noclutter/tripo meshy_noclutter=data/ablations/noclutter/meshy --tag noclutter
# Encoding x shading set: the 9 grid scenes (vector_fields.CUE_GRID) rendered flat-shaded on the same ground truth.
# The runners pick the cases that have a file in --input-dir.
uv run python -m src.benchmark.render_shading_inputs
uv run python -m src.reconstruct.run_tripo --run --set full --input-dir data/ablations/flat_inputs --out-dir data/ablations/flat/tripo
uv run python -m src.reconstruct.run_meshy --set full --input-dir data/ablations/flat_inputs --out-dir data/ablations/flat/meshy
uv run python -m src.eval.evaluate_3d --set full --input-dir data/ablations/flat_inputs --runs tripo_flat=data/ablations/flat/tripo meshy_flat=data/ablations/flat/meshy --tag flat
# Flat seeds 43 and 44 on the arrows; the taxonomy brackets them with tripo_flat (VARIANT_SEED_LABELS)
uv run python -m src.reconstruct.run_tripo --run --set full --case syn_arrow_glyphs --seed 43 --input-dir data/ablations/flat_inputs --out-dir data/ablations/flat_seed43/tripo
uv run python -m src.eval.evaluate_3d --set full --cases syn_arrow_glyphs --input-dir data/ablations/flat_inputs --runs tripo_flat_s43=data/ablations/flat_seed43/tripo tripo_flat_s44=data/ablations/flat_seed44/tripo --tag flat
```

Each runner's docstring lists its options for seeds, multi-view input and output folders used by the Step 1.3b experiments.

## Interactive explorer

A local web app over the results above, for looking at the reconstructions rather than their tables:

```sh
uv run python app/demo.py            # then open http://127.0.0.1:7860
uv run python app/demo.py --prepare  # optional: build the mesh cache for every run first (~25 min)
```

It has three tabs:

1. **Figure search.** Search VIS30K by figure (one of the 20 benchmark figures, a VIS30K id or a random flow figure), by uploading an image, or by text. DINOv2, SigLIP 2 and their weighted mix are shown side by side, and a slider sets the mix weight. Each result carries its VIS30K encoding and dimension labels and, for the 367 labelled figures, the viewer tasks it supports. Labels shared with the query are highlighted.
2. **3D inspector.** The ground truth and up to five reconstructions of a case, side by side, in the pose the evaluation aligned them to. All views turn together under one camera, with preset views matching the render sheets. A table gives each run's metrics and task levels; hover over a level to see why it was given.
3. **Tasks and failures.** The Pass / Degraded / Broken matrix, filtered by figure kind, variant, model and level, with per-model totals and seed brackets. Below it is the table of failures against tasks.

The app needs nothing beyond the project's dependencies: it runs on Python's standard-library HTTP server with a small WebGL viewer, and it listens on 127.0.0.1 only. It reads the result tables, `data/` (meshes, VIS30K images and the embedding index) and the locally cached DINOv2 and SigLIP 2 weights. It never downloads anything. The first time a mesh is shown, it is decimated to 300k faces and cached in `data/app_cache/`, which takes up to about 20 s for the largest meshes. The eval tables do not store the pose of real-figure runs, so the app recomputes it once with the evaluator's own alignment.

## Benchmarking a new generator

1. Generate one mesh per case from the same single input image the other models saw: `data/synthetic_gt/<case_id>/input_front.png` for the synthetic scenes, `data/real_vector_fields/<case_id>.png` for the real figures. Save each as `data/reconstructions/<name>/<case_id>.glb`, in the generator's own frame (the evaluation finds the pose). Cases without a mesh are skipped.
2. Add `<name>` to `evaluation.models` in `configs/benchmark.yaml`. `verify_meshes --set full` then shows its coverage, and later full runs include it.
3. Score it on its own and merge its rows into the existing table. The other models' rows are left as they are:

   ```bash
   uv run python -m src.eval.evaluate_3d --set full --runs <name>=data/reconstructions/<name>
   ```

   Its case sheets are written as `results/figures/multiview_<case_id>_<name>.png`.
4. Re-run the steps that read the table: `task_probes --set full`, `taxonomy --set full` and `geometry_secondary --set full`. The task matrix gets a column for the new model. Measured cells are filled in automatically; visual judgments show as – until they are added to `configs/task_judgments.yaml` (one line per cell, with a reason).

<!-- gallery:start (generated by src/eval/export_gallery.py) -->

## Gallery

* **Multi-view sheets:** the top row is the ground truth; each further row is one reconstruction, aligned to the ground truth and rendered with the same camera and lights. Columns are five views: front (the input view), 45°, side, back and top; only the front was visible to a single-view generator. Row labels give surface bloat and thickness vs. the ground truth, the number of separate pieces, and DINOv2 similarity from the front to the novel views.
* **Component sheets:** every separate piece of a mesh gets its own colour, so a mesh in one colour is a single fused piece.
* Images are 1600 px JPEG copies; `src/eval/evaluate_3d.py` regenerates the full-resolution PNGs.
* Sheets for the two real VIS30K figures, the cleaned-input sheets and the similarity-search grids contain figures from published IEEE papers, so they are not in this public repository. Their metrics are in the tables above.

### Pilot: single-view reconstructions

Seed 42 (Meshy: run 1). Rows: VTK ground truth, Tripo v3, Meshy 7.5, TRELLIS.2, Hunyuan3D-2.1.

**Swirling vortex: 14 helical streamtubes around a vertical core**

![Swirling vortex: 14 helical streamtubes around a vertical core](results/gallery/pilot/multiview_syn_swirl_vortex.jpg)

**Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces**

![Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces](results/gallery/pilot/components_syn_swirl_vortex.jpg)

**Curved stent: 8 helical streamtubes inside 12 open stent rings**

![Curved stent: 8 helical streamtubes inside 12 open stent rings](results/gallery/pilot/multiview_syn_curved_stent_flow.jpg)

**Curved stent: 8 helical streamtubes inside 12 open stent rings: separate pieces**

![Curved stent: 8 helical streamtubes inside 12 open stent rings: separate pieces](results/gallery/pilot/components_syn_curved_stent_flow.jpg)

**Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink**

![Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink](results/gallery/pilot/multiview_syn_arrow_glyphs.jpg)

**Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink: separate pieces**

![Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink: separate pieces](results/gallery/pilot/components_syn_arrow_glyphs.jpg)

### Step 1.3b: multi-view input

Tripo v3 and Meshy given four GT views (front, left, back, right) instead of one. `tripo_mv_unswapped` is the left/right convention test: Tripo reads "left" as the object's left, so its runs swap the two side views. Here side_90 and back_180 were inputs; angle_45 and top are the only unseen views.

**Swirling vortex: 14 helical streamtubes around a vertical core**

![Swirling vortex: 14 helical streamtubes around a vertical core](results/gallery/ablations/multiview/multiview_syn_swirl_vortex.jpg)

**Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces**

![Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces](results/gallery/ablations/multiview/components_syn_swirl_vortex.jpg)

**Curved stent: 8 helical streamtubes inside 12 open stent rings**

![Curved stent: 8 helical streamtubes inside 12 open stent rings](results/gallery/ablations/multiview/multiview_syn_curved_stent_flow.jpg)

**Curved stent: 8 helical streamtubes inside 12 open stent rings: separate pieces**

![Curved stent: 8 helical streamtubes inside 12 open stent rings: separate pieces](results/gallery/ablations/multiview/components_syn_curved_stent_flow.jpg)

**Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink**

![Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink](results/gallery/ablations/multiview/multiview_syn_arrow_glyphs.jpg)

**Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink: separate pieces**

![Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink: separate pieces](results/gallery/ablations/multiview/components_syn_arrow_glyphs.jpg)

### Step 1.3b: run-to-run variation

Seeds 43 and 44 for Tripo v3, TRELLIS.2 and Hunyuan3D-2.1; repeat runs 2 and 3 for Meshy (no seed parameter).

**Swirling vortex: 14 helical streamtubes around a vertical core**

![Swirling vortex: 14 helical streamtubes around a vertical core](results/gallery/ablations/seeds/multiview_syn_swirl_vortex.jpg)

**Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces**

![Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces](results/gallery/ablations/seeds/components_syn_swirl_vortex.jpg)

**Curved stent: 8 helical streamtubes inside 12 open stent rings**

![Curved stent: 8 helical streamtubes inside 12 open stent rings](results/gallery/ablations/seeds/multiview_syn_curved_stent_flow.jpg)

**Curved stent: 8 helical streamtubes inside 12 open stent rings: separate pieces**

![Curved stent: 8 helical streamtubes inside 12 open stent rings: separate pieces](results/gallery/ablations/seeds/components_syn_curved_stent_flow.jpg)

**Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink**

![Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink](results/gallery/ablations/seeds/multiview_syn_arrow_glyphs.jpg)

**Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink: separate pieces**

![Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink: separate pieces](results/gallery/ablations/seeds/components_syn_arrow_glyphs.jpg)

### Step 1.3b: Hunyuan3D-2.1 without background removal

`check_box_rembg=False`: the arrow glyphs that background removal erased come back.

**Swirling vortex: 14 helical streamtubes around a vertical core**

![Swirling vortex: 14 helical streamtubes around a vertical core](results/gallery/ablations/settings/multiview_syn_swirl_vortex.jpg)

**Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces**

![Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces](results/gallery/ablations/settings/components_syn_swirl_vortex.jpg)

**Curved stent: 8 helical streamtubes inside 12 open stent rings**

![Curved stent: 8 helical streamtubes inside 12 open stent rings](results/gallery/ablations/settings/multiview_syn_curved_stent_flow.jpg)

**Curved stent: 8 helical streamtubes inside 12 open stent rings: separate pieces**

![Curved stent: 8 helical streamtubes inside 12 open stent rings: separate pieces](results/gallery/ablations/settings/components_syn_curved_stent_flow.jpg)

**Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink**

![Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink](results/gallery/ablations/settings/multiview_syn_arrow_glyphs.jpg)

**Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink: separate pieces**

![Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink: separate pieces](results/gallery/ablations/settings/components_syn_arrow_glyphs.jpg)

### Step 1.3b: Hunyuan3D-2mv multi-view tests (dropped)

Hunyuan3D-2mv with the side views in both left/right orders. Its output was fragmented, so Hunyuan3D was left out of the multi-view comparison.

**Swirling vortex: 14 helical streamtubes around a vertical core**

![Swirling vortex: 14 helical streamtubes around a vertical core](results/gallery/ablations/convtest/multiview_syn_swirl_vortex.jpg)

**Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces**

![Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces](results/gallery/ablations/convtest/components_syn_swirl_vortex.jpg)

### Step 1.3b: Hunyuan3D-2mv multi-view tests without background removal (dropped)

Same test with background removal off; still fragmented.

**Swirling vortex: 14 helical streamtubes around a vertical core**

![Swirling vortex: 14 helical streamtubes around a vertical core](results/gallery/ablations/convtest_norembg/multiview_syn_swirl_vortex.jpg)

**Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces**

![Swirling vortex: 14 helical streamtubes around a vertical core: separate pieces](results/gallery/ablations/convtest_norembg/components_syn_swirl_vortex.jpg)

<!-- gallery:end -->
