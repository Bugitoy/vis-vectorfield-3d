"""Step 1.3b (pilot of the Step 2.2 Raw-vs-Cleaned ablation): remove non-data clutter from a figure.

Two operations, chosen per figure (see RECIPES), using only numpy/scipy/PIL:

  thin_lines      Delete 1-2 px wide strokes that are not attached to any thick structure:
                  e.g. a plot's thin bounding-box outline drawn around thick streamtubes. A pixel
                  survives if it lies within `keep_px` of a structure at least 3 px wide.
  border_panels   Delete large flat-coloured regions that touch the image border: e.g. walls or
                  floor patches of the rendered domain. Candidates are pixels of a flat grey/black
                  or a saturated-blue panel colour; only connected regions touching the border and
                  covering >= `min_area_frac` of the image are removed, after a large opening so
                  thin streamlines touching a panel are not removed with it. Interior objects of
                  the same colour (2009's obstacle bar) do not touch the border and stay.

Both finish by snapping faint low-saturation pixels (all channels > 225) to pure white and
compositing any alpha onto white. Every figure's removed-pixel fraction is logged next to the output.

Usage:
    uv run python -m src.data.clean_figure
Writes data/ablations/cleaned_inputs/<case_id>.png + cleaning_log.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from src.reconstruct.pilot_cases import PILOT_FIVE

OUT_DIR = Path("data/ablations/cleaned_inputs")

RECIPES: dict[str, list[tuple[str, dict]]] = {
    # Thick streamtubes inside a thin grey bounding-box outline (Tripo built the outline into a box)
    "real_streamlines_vis2010": [("thin_lines", {"keep_px": 2})],
    # Flow loops between a grey (left) and black (right) wall, with blue floor corners
    "real_flow_loops_vis2009": [("border_panels", {"min_area_frac": 0.01})],
}


def _to_rgb_on_white(path: Path) -> np.ndarray:
    im = Image.open(path)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im)
    return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()


def _foreground(rgb: np.ndarray, thresh: int = 30) -> np.ndarray:
    return (255 - rgb.astype(np.int16)).max(axis=-1) > thresh


def remove_thin_lines(rgb: np.ndarray, keep_px: int = 2) -> np.ndarray:
    """Mask of foreground pixels that are not within keep_px of a >= 3 px wide structure."""
    fg = _foreground(rgb)
    thick = ndimage.binary_opening(fg, structure=np.ones((3, 3), bool))
    near_thick = ndimage.binary_dilation(thick, iterations=keep_px)
    return fg & ~near_thick


def remove_border_panels(rgb: np.ndarray, min_area_frac: float = 0.01) -> np.ndarray:
    """Mask of large flat grey/black/blue regions that touch the image border."""
    x = rgb.astype(np.int16)
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    v = x.max(axis=-1)
    sat = v - x.min(axis=-1)
    grey_or_black = (sat < 25) & (v < 200)
    blue_panel = (b - r > 40) & (b > 150) & (g > 110)  # light floor blue, not navy streamlines
    cand_raw = grey_or_black | blue_panel
    # Large opening: panels survive, thin lines (streamlines touching a panel) are cut off
    cand = ndimage.binary_opening(cand_raw, structure=np.ones((9, 9), bool))
    lab, n = ndimage.label(cand)
    h, w = cand.shape
    border = np.zeros_like(cand)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    remove = np.zeros_like(cand)
    for i in range(1, n + 1):
        comp = lab == i
        if comp.sum() >= min_area_frac * h * w and (comp & border).any():
            remove |= comp
    # Regrow up to 8 px into panel-coloured pixels (pointed panel tips the opening cut off; at most
    # 8 px of an attached dark line), then catch the anti-aliased edges
    remove = ndimage.binary_dilation(remove, iterations=8) & cand_raw | remove
    return ndimage.binary_dilation(remove, iterations=2)


OPS = {"thin_lines": remove_thin_lines, "border_panels": remove_border_panels}


def clean(path: Path, recipe: list[tuple[str, dict]]) -> tuple[np.ndarray, dict]:
    rgb = _to_rgb_on_white(path)
    stats: dict = {"source": path.as_posix(), "size": [int(rgb.shape[1]), int(rgb.shape[0])], "ops": []}
    for name, kw in recipe:
        mask = OPS[name](rgb, **kw)
        rgb[mask] = 255
        stats["ops"].append({"op": name, "params": kw, "removed_pixel_frac": round(float(mask.mean()), 4)})
    # Snap paper-white and faint grey remnants (outline/panel-edge anti-aliasing) to white;
    # data strokes in these figures are dark or saturated
    x = rgb.astype(np.int16)
    faint = (x.min(axis=-1) > 225) & (x.max(axis=-1) - x.min(axis=-1) < 30)
    rgb[faint] = 255
    return rgb, stats


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = {}
    for case in PILOT_FIVE:
        if case.case_id not in RECIPES:
            continue
        rgb, stats = clean(case.input_png, RECIPES[case.case_id])
        out = OUT_DIR / f"{case.case_id}.png"
        Image.fromarray(rgb).save(out)
        log[case.case_id] = {**stats, "output": out.as_posix()}
        print(f"{case.case_id}: {stats['ops']} -> {out}")
    (OUT_DIR / "cleaning_log.json").write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
