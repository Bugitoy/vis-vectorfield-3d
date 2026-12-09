"""Step 1.3b: Render front/left/back/right input views of each synthetic GT for the multi-view ablation.

Each view is rendered by the SAME function, camera, lights and size that made the pilot input
(`render_front_input_png` in generate_gt.py), with the GT mesh turned about the vertical axis
instead of moving the camera. Every view is therefore lit like the front input, as a turntable
photo set would be (moving the camera would leave the back view lit from behind).

View convention (camera position relative to the front view, which looks down -z with +y up):
  front  camera at +z            (the pilot input; re-rendered and checked against it)
  left   camera at the viewer's LEFT  (-x): mesh turned +90 deg about +y
  back   camera at -z            : mesh turned 180 deg
  right  camera at the viewer's RIGHT (+x): mesh turned -90 deg about +y
Neither Tripo nor Hunyuan3D documents which side its "left" key means; this file uses the
engineering-drawing convention, and runners can send the two sides swapped (--swap-left-right)
so src/eval/mirror_check.py can tell which convention a model reads.
Measured Dec 8 (vortex, a chiral helix): Tripo v3 reads "left" as the OBJECT's left side, i.e.
the camera at the viewer's right: sent swapped, its mesh fits the GT with voxel IoU 0.81 (vs 0.49,
and a better fit to the depth mirror, when sent unswapped). Tripo multi-view runs therefore use
--swap-left-right. Meshy infers the angles itself (order-free).

The eval's side_90 (camera at +x) and back_180 views are inputs in this mode, so the multi-view
comparison reports angle_45 and top as the only truly novel views.

Usage:
    uv run python -m src.benchmark.render_multiview_inputs              # the 3 pilot scenes
    uv run python -m src.benchmark.render_multiview_inputs --set full   # every synthetic scene
Writes data/ablations/multiview_inputs/<case_id>/{front,left,back,right}.png + views.json. The
clutter variants are skipped: their GT is the base scene's, so clutter-free views of them would
repeat the base scene's set.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
import yaml
from PIL import Image

from src.benchmark.generate_gt import render_front_input_png
from src.reconstruct.pilot_cases import PILOT_FIVE, synthetic_cases

OUT_ROOT = Path("data/ablations/multiview_inputs")
# view -> mesh rotation about +y (degrees); camera ends up at the opposite azimuth
VIEW_MESH_YAW = {"front": 0.0, "left": 90.0, "back": 180.0, "right": -90.0}


def _yaw(mesh: trimesh.Trimesh, deg: float) -> trimesh.Trimesh:
    out = mesh.copy()
    out.apply_transform(trimesh.transformations.rotation_matrix(np.radians(deg), [0.0, 1.0, 0.0]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Render front/left/back/right GT input views for the multi-view ablation.")
    ap.add_argument("--set", choices=["pilot", "full"], default="pilot",
                    help="pilot = the 3 Pass 1 scenes; full = every synthetic scene except the clutter variants.")
    args = ap.parse_args()
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text(encoding="utf-8"))
    size = tuple(cfg["benchmark"]["render_size"])
    cases = [c for c in PILOT_FIVE if c.kind == "synthetic"] if args.set == "pilot" else synthetic_cases()
    for case in cases:
        tasks_gt = case.gt_glb.parent / "tasks_gt.json"
        if tasks_gt.exists() and "base_case" in json.loads(tasks_gt.read_text(encoding="utf-8")):
            print(f"{case.case_id}: skipped (clutter variant; its GT is the base scene's)")
            continue
        mesh = trimesh.load(case.gt_glb, force="mesh")
        case_dir = OUT_ROOT / case.case_id
        for view, yaw in VIEW_MESH_YAW.items():
            render_front_input_png(_yaw(mesh, yaw), case_dir / f"{view}.png", size=size)
        # The re-rendered front must reproduce the pilot input, or the views don't match what the
        # single-image runs saw
        a = np.asarray(Image.open(case_dir / "front.png").convert("RGB"), dtype=np.int16)
        b = np.asarray(Image.open(case.input_png).convert("RGB"), dtype=np.int16)
        diff = float(np.abs(a - b).mean())
        if diff > 1.0:
            raise SystemExit(f"{case.case_id}: re-rendered front differs from the pilot input (mean |diff| {diff:.2f})")
        (case_dir / "views.json").write_text(
            json.dumps(
                {
                    "case_id": case.case_id,
                    "renderer": "src.benchmark.generate_gt.render_front_input_png (same camera + lights)",
                    "mesh_yaw_deg_about_+y": VIEW_MESH_YAW,
                    "camera_side": {"front": "+z", "left": "-x (viewer's left)", "back": "-z", "right": "+x (viewer's right)"},
                    "front_vs_pilot_input_mean_abs_diff": round(diff, 3),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"{case.case_id}: front/left/back/right -> {case_dir} (front vs pilot input |diff| {diff:.3f})")


if __name__ == "__main__":
    main()
