"""Step 2.2: Render flat-shaded inputs for the encoding x shading set (vector_fields.CUE_GRID).

Each scene in the grid (3 fields x thin lines / tubes / glyphs) is rendered twice by the same function,
camera and size that made its single-view input (`render_front_input_png` in generate_gt.py):
  lit  = the existing input_front.png (re-rendered here and checked against it)
  flat = lighting off: every surface in its flat colormap colour, with no shading or highlights, like a
         flat-coloured paper figure. Occlusion, perspective and line width are unchanged.
The flat input shares the scene's ground truth, so shading is the only difference. Runners take it with
--input-dir data/ablations/flat_inputs, as the clutter-free inputs did.

Usage:
    uv run python -m src.benchmark.generate_gt --cases syn_dipole_lines ...   # grid scenes first
    uv run python -m src.benchmark.render_shading_inputs
Writes data/ablations/flat_inputs/<case_id>.png + shading.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
import yaml
from PIL import Image

from src.benchmark.generate_gt import render_front_input_png
from src.benchmark.vector_fields import CUE_GRID

GT_ROOT = Path("data/synthetic_gt")
OUT_DIR = Path("data/ablations/flat_inputs")
SCRATCH = OUT_DIR / "_lit_check"


def _mean_abs_diff(a: Path, b: Path) -> float:
    x = np.asarray(Image.open(a).convert("RGB"), dtype=np.int16)
    y = np.asarray(Image.open(b).convert("RGB"), dtype=np.int16)
    return float(np.abs(x - y).mean())


def main() -> None:
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text(encoding="utf-8"))
    size = tuple(cfg["benchmark"]["render_size"])
    rows = []
    for (field, encoding), case_id in CUE_GRID.items():
        case_dir = GT_ROOT / case_id
        if not (case_dir / "gt.glb").exists():
            raise SystemExit(f"{case_id}: no ground truth yet; run generate_gt --cases {case_id} first")
        mesh = trimesh.load(case_dir / "gt.glb", force="mesh")
        # The lit re-render must reproduce the input the generators saw, or flat vs lit is not a clean pair
        lit = SCRATCH / f"{case_id}.png"
        render_front_input_png(mesh, lit, size=size)
        lit_diff = _mean_abs_diff(lit, case_dir / "input_front.png")
        if lit_diff > 1.0:
            raise SystemExit(f"{case_id}: lit re-render differs from input_front.png (mean |diff| {lit_diff:.2f})")
        flat = OUT_DIR / f"{case_id}.png"
        render_front_input_png(mesh, flat, size=size, lighting=False)
        flat_diff = _mean_abs_diff(flat, case_dir / "input_front.png")
        rows.append({"case_id": case_id, "field": field, "encoding": encoding,
                     "lit_rerender_mean_abs_diff": round(lit_diff, 3), "flat_vs_lit_mean_abs_diff": round(flat_diff, 2)})
        print(f"{case_id:26s} {field:15s} {encoding:7s} lit re-render |diff| {lit_diff:.3f}, flat vs lit {flat_diff:.2f}")
    for p in SCRATCH.glob("*.png"):
        p.unlink()
    SCRATCH.rmdir()
    (OUT_DIR / "shading.json").write_text(json.dumps({
        "renderer": "src.benchmark.generate_gt.render_front_input_png(lighting=False), same camera and size",
        "cases": rows,
    }, indent=2), encoding="utf-8")
    print(f"{len(rows)} flat inputs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
