"""Step 1.2 / 2.2: Verify standardized .glb drop-ins across the generators.

Usage:
    uv run python -m src.reconstruct.verify_meshes               # the 5 Pass 1 pilot cases
    uv run python -m src.reconstruct.verify_meshes --set full    # the Pass 2 benchmark (32 cases)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import trimesh
import yaml

from src.reconstruct.pilot_cases import PILOT_FIVE, benchmark_cases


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
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--set", choices=["pilot", "full"], default="pilot", help="Which cases (default: %(default)s).")
    case_set = ap.parse_args().set
    cases = PILOT_FIVE if case_set == "pilot" else benchmark_cases()
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text(encoding="utf-8"))
    recon_root = Path(cfg["paths"]["reconstructions_dir"])
    models = list(cfg["evaluation"]["models"])

    header = f"{'Case ID':34s} | " + " | ".join(f"{m:20s}" for m in models)
    print(f"\n=== Reconstruction Mesh Readiness ({case_set}: {len(cases)} cases) ===")
    print(header)
    print("-" * len(header))

    total = len(cases) * len(models)
    ready = 0
    for case in cases:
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
        print(f"{case.case_id:34s} | " + " | ".join(cells))

    print(f"\nReady: {ready}/{total} reconstructed .glb meshes.")
    if ready < total:
        flag = "" if case_set == "pilot" else " --set full"
        print(
            "Next: generate the missing meshes with the runners (keys in .env), then re-run this script:\n"
            f"  uv run python -m src.reconstruct.run_tripo --run{flag}      (TRIPO_API_KEY)\n"
            f"  uv run python -m src.reconstruct.run_meshy{flag}            (MESHY_API_KEY, Meshy Pro)\n"
            f"  uv run python -m src.reconstruct.run_trellis2{flag}         (HF_TOKEN, microsoft/TRELLIS.2 Space)\n"
            f"  uv run python -m src.reconstruct.run_hunyuan3d{flag}        (HF_TOKEN, tencent/Hunyuan3D-2.1 Space)"
        )
        sys.exit(0)


if __name__ == "__main__":
    main()
