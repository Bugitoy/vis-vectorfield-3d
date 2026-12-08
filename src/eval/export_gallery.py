"""Export web-size copies of the synthetic-scene result sheets and a browsable results/README.md.

results/figures/ stays out of git (full-resolution PNGs, and some sheets contain VIS30K figures
from IEEE papers). This writes JPEG copies of the sheets that show only our own synthetic VTK
scenes and the models' reconstructions of them to results/gallery/ (tracked), plus a README that
displays them on GitHub.

Only files named multiview_syn_* or components_syn_* are exported (an allowlist), and any
path containing "real_" is refused, so sheets with paper figures cannot be published by accident.

Usage:
    uv run python -m src.eval.export_gallery
"""

from __future__ import annotations

import re
from pathlib import Path

from PIL import Image

SRC = Path("results/figures")
OUT = Path("results/gallery")
README = Path("results/README.md")
MAX_WIDTH = 1600
QUALITY = 85
ALLOW = re.compile(r"^(multiview|components)_syn_[a-z_]+\.png$")

CASES = {
    "syn_swirl_vortex": "Swirling vortex: 14 helical streamtubes around a vertical core",
    "syn_curved_stent_flow": "Curved stent: 8 helical streamtubes inside 12 open stent rings",
    "syn_arrow_glyphs": "Source-sink dipole: 80 arrow glyphs (162 pieces) around an orange source and a blue sink",
}
SECTIONS = [
    ("", "Pilot: single-view reconstructions",
     "Seed 42 (Meshy: run 1). Rows: VTK ground truth, Tripo v3, Meshy 7.5, TRELLIS.2, Hunyuan3D-2.1."),
    ("ablations/multiview", "Step 1.3b: multi-view input",
     "Tripo v3 and Meshy given four GT views (front, left, back, right) instead of one. `tripo_mv_unswapped` is the "
     "left/right convention test: Tripo reads \"left\" as the object's left, so its runs swap the two side views. "
     "Here side_90 and back_180 were inputs; angle_45 and top are the only unseen views."),
    ("ablations/seeds", "Step 1.3b: run-to-run variation",
     "Seeds 43 and 44 for Tripo v3, TRELLIS.2 and Hunyuan3D-2.1; repeat runs 2 and 3 for Meshy (no seed parameter)."),
    ("ablations/settings", "Step 1.3b: Hunyuan3D-2.1 without background removal",
     "`check_box_rembg=False`: the arrow glyphs that background removal erased come back."),
    ("ablations/convtest", "Step 1.3b: Hunyuan3D-2mv multi-view tests (dropped)",
     "Hunyuan3D-2mv with the side views in both left/right orders. Its output was fragmented, so Hunyuan3D was left "
     "out of the multi-view comparison."),
    ("ablations/convtest_norembg", "Step 1.3b: Hunyuan3D-2mv multi-view tests without background removal (dropped)",
     "Same test with background removal off; still fragmented."),
]


def export() -> dict[str, list[Path]]:
    OUT.mkdir(parents=True, exist_ok=True)
    keep: set[Path] = set()
    by_section: dict[str, list[Path]] = {}
    for sub, _, _ in SECTIONS:
        folder = SRC / sub if sub else SRC
        for png in sorted(folder.glob("*.png")):
            if not ALLOW.match(png.name) or "real_" in png.as_posix():
                continue
            dst = OUT / (Path(sub) if sub else Path("pilot")) / png.with_suffix(".jpg").name
            dst.parent.mkdir(parents=True, exist_ok=True)
            im = Image.open(png).convert("RGB")
            if im.width > MAX_WIDTH:
                im = im.resize((MAX_WIDTH, round(im.height * MAX_WIDTH / im.width)), Image.Resampling.LANCZOS)
            im.save(dst, "JPEG", quality=QUALITY, optimize=True, progressive=True)
            keep.add(dst)
            by_section.setdefault(sub, []).append(dst)
    for old in OUT.rglob("*.jpg"):  # mirror: drop copies whose source sheet is gone
        if old not in keep:
            old.unlink()
    return by_section


def write_readme(by_section: dict[str, list[Path]]) -> None:
    md = [
        "# Results",
        "",
        "Pilot of a benchmark asking whether image-to-3D generators can turn 3D vector-field figures into usable 3D "
        "models. Four generators (Tripo v3, Meshy 7.5, TRELLIS.2, Hunyuan3D-2.1) reconstruct three synthetic VTK "
        "scenes, where the true 3D geometry is known, and two real VIS30K figures.",
        "",
        "## Tables",
        "",
        "* [`3d_eval_metrics.csv`](3d_eval_metrics.csv): per-reconstruction metrics (alignment, thickness, bloat, "
        "pieces, voxel IoU, DINOv2/SigLIP 2 similarity per view).",
        "* [`ablations/step1_3b_summary.md`](ablations/step1_3b_summary.md): run-to-run spread, multi-view input, "
        "cleaned inputs, generator settings.",
        "* [`figure_task_matrix.md`](figure_task_matrix.md): which viewer tasks (Forsberg, Chen & Laidlaw, IEEE TVCG "
        "2009) each reconstruction still supports.",
        "",
        "## How to read the sheets",
        "",
        "* **Multi-view sheets:** the top row is the ground truth; each further row is one reconstruction, aligned to "
        "the ground truth and rendered with the same camera and lights. Columns are five views: front (the input "
        "view), 45°, side, back and top; only the front was visible to a single-view generator. Row labels give "
        "surface bloat and thickness vs. the ground truth, the number of separate pieces, and DINOv2 similarity from "
        "the front to the novel views.",
        "* **Component sheets:** every separate piece of a mesh gets its own colour, so a mesh in one colour is a "
        "single fused piece.",
        "* Images are 1600 px JPEG copies; the full-resolution PNGs are regenerated by `src/eval/evaluate_3d.py`.",
        "",
    ]
    for sub, title, note in SECTIONS:
        files = by_section.get(sub, [])
        if not files:
            continue
        md += [f"## {title}", "", note, ""]
        for case_id, caption in CASES.items():
            for kind in ("multiview", "components"):
                f = next((p for p in files if p.stem == f"{kind}_{case_id}"), None)
                if f is None:
                    continue
                label = caption if kind == "multiview" else f"{caption}: separate pieces"
                md += [f"**{label}**", "", f"![{label}]({f.relative_to(README.parent).as_posix()})", ""]
    md += [
        "## Not shown here",
        "",
        "Sheets for the two real VIS30K figures, the cleaned-input sheets and the similarity-search grids contain "
        "figures from published IEEE papers, so they are not in this public repository. Their metrics are in the "
        "tables above.",
        "",
        "_Generated by `src/eval/export_gallery.py`._",
        "",
    ]
    README.write_text("\n".join(md), encoding="utf-8")


def main() -> None:
    by_section = export()
    write_readme(by_section)
    files = sorted(OUT.rglob("*.jpg"))
    size = sum(f.stat().st_size for f in files)
    print(f"Wrote {len(files)} images ({size / 1048576:.1f} MB) to {OUT} and {README}")


if __name__ == "__main__":
    main()
