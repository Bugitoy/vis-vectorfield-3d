"""Shared Pass 1 pilot case definitions (3 synthetic VTK + 2 real VIS30K figures)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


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
