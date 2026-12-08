"""Shared case definitions.

PILOT_FIVE: the Pass 1 pilot (3 synthetic VTK + 2 real VIS30K figures), kept as the default so every
Pass 1 command reproduces. benchmark_cases(): the Pass 2 benchmark, every synthetic case in
vector_fields.SYNTHETIC_CASES plus every real figure in configs/real_figures.yaml (pilot cases keep
their entries from PILOT_FIVE).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

SYNTHETIC_GT_DIR = Path("data/synthetic_gt")
REAL_DIR = Path("data/real_vector_fields")
REAL_SELECTION = Path("configs/real_figures.yaml")


@dataclass(frozen=True)
class PilotCase:
    case_id: str
    kind: str  # "synthetic" or "real"
    input_png: Path
    gt_glb: Path | None
    description: str


PILOT_FIVE: list[PilotCase] = [
    PilotCase(
        case_id="syn_swirl_vortex",
        kind="synthetic",
        input_png=Path("data/synthetic_gt/syn_swirl_vortex/input_front.png"),
        gt_glb=Path("data/synthetic_gt/syn_swirl_vortex/gt.glb"),
        description="VTK capped swirling streamtube vortex (open helical gaps)",
    ),
    PilotCase(
        case_id="syn_curved_stent_flow",
        kind="synthetic",
        input_png=Path("data/synthetic_gt/syn_curved_stent_flow/input_front.png"),
        gt_glb=Path("data/synthetic_gt/syn_curved_stent_flow/gt.glb"),
        description="VTK helical streamtubes inside curved open stent rings",
    ),
    PilotCase(
        case_id="syn_arrow_glyphs",
        kind="synthetic",
        input_png=Path("data/synthetic_gt/syn_arrow_glyphs/input_front.png"),
        gt_glb=Path("data/synthetic_gt/syn_arrow_glyphs/gt.glb"),
        description="VTK 3D source-sink dipole disconnected arrow glyphs",
    ),
    PilotCase(
        case_id="real_streamlines_vis2010",
        kind="real",
        input_png=Path("data/real_vector_fields/real_streamlines_vis2010.png"),
        gt_glb=None,
        description="VIS30K Vis 2010: View-Dependent Streamlines for 3D Vector fields",
    ),
    PilotCase(
        case_id="real_flow_loops_vis2009",
        kind="real",
        input_png=Path("data/real_vector_fields/real_flow_loops_vis2009.png"),
        gt_glb=None,
        description="VIS30K Vis 2009: 3D SPH Flow Loops around obstacle",
    ),
]


def synthetic_cases() -> list[PilotCase]:
    from src.benchmark.vector_fields import SYNTHETIC_CASES  # imported here: it loads VTK

    pilot = {c.case_id: c for c in PILOT_FIVE}
    out = []
    for case_id in SYNTHETIC_CASES:
        if case_id in pilot:
            out.append(pilot[case_id])
            continue
        case_dir = SYNTHETIC_GT_DIR / case_id
        tasks = case_dir / "tasks_gt.json"
        title = json.loads(tasks.read_text(encoding="utf-8"))["title"] if tasks.exists() else case_id
        out.append(PilotCase(case_id, "synthetic", case_dir / "input_front.png", case_dir / "gt.glb", f"VTK {title}"))
    return out


def real_cases() -> list[PilotCase]:
    pilot = {c.case_id: c for c in PILOT_FIVE}
    out = []
    for fig in yaml.safe_load(REAL_SELECTION.read_text(encoding="utf-8"))["figures"]:
        case_id = fig["case_id"]
        out.append(pilot.get(case_id) or PilotCase(
            case_id, "real", REAL_DIR / f"{case_id}.png", None,
            f"VIS30K {fig['image_id']}: {fig['encoding']} ({fig['clutter']})",
        ))
    return out


def benchmark_cases() -> list[PilotCase]:
    return synthetic_cases() + real_cases()
