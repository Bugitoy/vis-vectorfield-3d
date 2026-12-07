"""Step 1.2: Verify standardized .glb drop-ins across Tripo, Meshy, and TRELLIS.2.

Usage:
    uv run python -m src.reconstruct.verify_meshes
"""

from __future__ import annotations

import sys
from pathlib import Path

import trimesh
import yaml

from src.reconstruct.pilot_cases import PILOT_FIVE


def inspect_glb(path: Path) -> tuple[bool, str]:
    try:
        mesh = trimesh.load(path, force="mesh")
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
            return False, "EMPTY"
        welded = mesh.copy()
        welded.merge_vertices()
        wt = "WT" if welded.is_watertight else "open"
        return True, f"OK ({len(mesh.faces):,}f, {wt})"
    except Exception as exc:
        return False, f"ERR ({type(exc).__name__})"


def main() -> None:
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text(encoding="utf-8"))
    recon_root = Path(cfg["paths"]["reconstructions_dir"])
    models = list(cfg["evaluation"]["models"])

    header = f"{'Case ID':28s} | " + " | ".join(f"{m:20s}" for m in models)
    print("\n=== Step 1.2 Reconstruction Mesh Readiness ===")
    print(header)
    print("-" * len(header))

    total = len(PILOT_FIVE) * len(models)
    ready = 0
    for case in PILOT_FIVE:
        cells = []
        for m in models:
            glb = recon_root / m / f"{case.case_id}.glb"
            if not glb.exists():
                cells.append(f"{'MISSING':20s}")
            else:
                ok, msg = inspect_glb(glb)
                if ok:
                    ready += 1
                cells.append(f"{msg:20s}")
        print(f"{case.case_id:28s} | " + " | ".join(cells))

    print(f"\nReady: {ready}/{total} reconstructed .glb meshes.")
    if ready < total:
        print(
            "Next: generate the missing meshes with the runners (keys in .env), then re-run this script:\n"
            "  uv run python -m src.reconstruct.run_tripo --run      (TRIPO_API_KEY)\n"
            "  uv run python -m src.reconstruct.run_meshy            (MESHY_API_KEY, Meshy Pro)\n"
            "  uv run python -m src.reconstruct.run_trellis2         (HF_TOKEN, microsoft/TRELLIS.2 Space)\n"
            "  uv run python -m src.reconstruct.run_hunyuan3d        (HF_TOKEN, tencent/Hunyuan3D-2.1 Space)"
        )
        sys.exit(0)


if __name__ == "__main__":
    main()
