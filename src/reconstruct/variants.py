"""Shared command-line options for running a generator on an experiment variant (Step 1.3b / 2.2).

Every runner keeps its pinned baseline (data/reconstructions/<model>/, seed 42, the pilot input
PNGs) as the default. These options redirect a run to a variant without touching the baseline:

  --out-dir DIR     write <case_id>.glb + run_log.json here instead of the baseline folder
  --seed N          generator seed (where the API has one)
  --input-dir DIR   use DIR/<case_id>.png as the input instead of the pilot PNG (e.g. cleaned figures)
  --views-dir DIR   multi-view input: DIR/<case_id>/{front,left,back,right}.png
                    (left = camera at the viewer's left of the front view; see
                    src/benchmark/render_multiview_inputs.py)
  --swap-left-right send left as 'right' and right as 'left' (Tripo and Hunyuan3D do not document
                    which side 'left' is; the mirror check in src/eval/mirror_check.py tells.
                    Tripo v3 needs it: it reads 'left' as the object's own left side)
  --set pilot|full  pilot = the 5 Pass 1 cases (default); full = the Pass 2 benchmark (12 synthetic +
                    20 real, src/reconstruct/pilot_cases.benchmark_cases)
  --case ID[,ID]    only these cases, from either set (default: all of --set, or all that have the
                    needed inputs)
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.reconstruct.pilot_cases import PILOT_FIVE, PilotCase, benchmark_cases

VIEW_NAMES = ("front", "left", "back", "right")


def add_variant_args(parser: argparse.ArgumentParser, default_out: Path, seed: bool = True, views: bool = False) -> None:
    parser.add_argument("--set", choices=["pilot", "full"], default="pilot",
                        help="pilot = the 5 Pass 1 cases; full = the Pass 2 benchmark (default: %(default)s).")
    parser.add_argument("--case", type=str, default=None, help="Only these case_ids (comma-separated).")
    parser.add_argument("--overwrite", action="store_true", help="Re-generate even if the .glb already exists.")
    parser.add_argument("--out-dir", type=Path, default=default_out, help="Output folder (default: %(default)s).")
    parser.add_argument("--input-dir", type=Path, default=None, help="Use <dir>/<case_id>.png as the input image.")
    if seed:
        parser.add_argument("--seed", type=int, default=42, help="Generator seed (default: %(default)s).")
    if views:
        parser.add_argument(
            "--views-dir", type=Path, default=None, help="Multi-view input: <dir>/<case_id>/{front,left,back,right}.png"
        )
        parser.add_argument(
            "--swap-left-right",
            action="store_true",
            help="Send the left render as 'right' and vice versa (tests the API's unstated side convention).",
        )


def select_cases(args: argparse.Namespace) -> list[PilotCase]:
    wanted = None if args.case is None else {c.strip() for c in args.case.split(",") if c.strip()}
    pool = PILOT_FIVE if wanted is None and getattr(args, "set", "pilot") == "pilot" else benchmark_cases()
    cases = [c for c in pool if wanted is None or c.case_id in wanted]
    if wanted is not None and len(cases) != len(wanted):
        known = {c.case_id for c in pool}
        raise SystemExit(f"Unknown case_id(s): {sorted(wanted - known)}")
    if getattr(args, "input_dir", None) is not None:
        cases = [c for c in cases if (args.input_dir / f"{c.case_id}.png").exists() or wanted is not None]
    if getattr(args, "views_dir", None) is not None:
        cases = [c for c in cases if (args.views_dir / c.case_id / "front.png").exists() or wanted is not None]
    if not cases:
        raise SystemExit("No cases have the requested inputs.")
    return cases


def input_png(case: PilotCase, args: argparse.Namespace) -> Path:
    if getattr(args, "input_dir", None) is not None:
        p = args.input_dir / f"{case.case_id}.png"
        if not p.exists():
            raise SystemExit(f"Missing input override: {p}")
        return p
    return case.input_png


def view_pngs(case: PilotCase, args: argparse.Namespace) -> dict[str, Path] | None:
    """Multi-view inputs for this case, front first, or None for single-image runs."""
    if getattr(args, "views_dir", None) is None:
        return None
    out = {v: args.views_dir / case.case_id / f"{v}.png" for v in VIEW_NAMES}
    out = {v: p for v, p in out.items() if p.exists()}
    if "front" not in out:
        raise SystemExit(f"Multi-view input needs a front view: {args.views_dir / case.case_id / 'front.png'}")
    if getattr(args, "swap_left_right", False):
        left, right = out.pop("left", None), out.pop("right", None)
        if right is not None:
            out["left"] = right
        if left is not None:
            out["right"] = left
    return out
