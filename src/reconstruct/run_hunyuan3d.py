"""Step 1.2 / 1.3b: Run Hunyuan3D (open-weight, Tencent) through the official Hugging Face Spaces.

Uses the Space's /generation_all endpoint (shape + texture) with a FIXED seed
(randomize_seed=False) and the Space's default sampler settings, so runs are reproducible.
No Tencent Cloud account is needed: the Spaces run on ZeroGPU with the HF_TOKEN from .env
(HF PRO gives the larger daily GPU quota).

Two Spaces:
  --space 2.1 (default)  tencent/Hunyuan3D-2.1, the benchmarked single-image model. Its Space
                         exposes mv_image_* inputs but ignores them (MV_MODE is only on for 'mv'
                         model paths), so it cannot run multi-view.
  --space 2mv            tencent/Hunyuan3D-2mv (Hunyuan3D-2 multi-view model, Space defaults:
                         turbo, 5 steps), via /shape_generation (shape only: the Space's texture
                         step fails). Used for the multi-view ablation as a within-model pair:
                         front view only vs. front/left/back/right (--views-dir).

Usage:
    uv run python -m src.reconstruct.run_hunyuan3d                        # all missing pilot cases
    uv run python -m src.reconstruct.run_hunyuan3d --case syn_swirl_vortex
    uv run python -m src.reconstruct.run_hunyuan3d --seed 43 --out-dir data/ablations/seed43/hunyuan3d
    uv run python -m src.reconstruct.run_hunyuan3d --no-rembg --out-dir data/ablations/settings/hunyuan3d_norembg
    uv run python -m src.reconstruct.run_hunyuan3d --space 2mv --views-dir data/ablations/multiview_inputs \
        --out-dir data/ablations/multiview/hunyuan3d_2mv
    (variant options: src/reconstruct/variants.py)
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

from gradio_client import Client, handle_file

from src.reconstruct.glb_compat import make_vtk_compatible
from src.reconstruct.run_tripo import load_dotenv_key
from src.reconstruct.variants import add_variant_args, input_png, select_cases, view_pngs

SPACES = {"2.1": "tencent/Hunyuan3D-2.1", "2mv": "tencent/Hunyuan3D-2mv"}
OUT_DIR = Path("data/reconstructions/hunyuan3d")

SEED = 42
SETTINGS = {  # Space defaults except the fixed seed
    "2.1": {"steps": 30, "guidance_scale": 5.0, "octree_resolution": 256, "check_box_rembg": True, "num_chunks": 8000},
    "2mv": {"steps": 5, "guidance_scale": 5.0, "octree_resolution": 256, "check_box_rembg": True, "num_chunks": 8000},
}


def _connect(space_id: str) -> Client:
    return Client(space_id, token=load_dotenv_key("HF_TOKEN") or None, verbose=False)


def _pick_glb(result) -> tuple[Path, list]:
    """/generation_all returns several outputs (untextured + textured mesh, viewer HTML, stats).
    Prefer the textured mesh: the last returned file whose name ends in .glb."""
    items = list(result) if isinstance(result, (list, tuple)) else [result]
    paths: list[Path] = []
    for it in items:
        val = it.get("value", it.get("path")) if isinstance(it, dict) else it
        if isinstance(val, str) and val.lower().endswith((".glb", ".obj", ".ply")):
            paths.append(Path(val))
    if not paths:
        raise RuntimeError(f"No mesh file in Space output: {items!r}")
    glbs = [p for p in paths if p.suffix.lower() == ".glb"]
    return (glbs[-1] if glbs else paths[-1]), [str(p) for p in paths]


def run_case(
    client: Client,
    space: str,
    settings: dict,
    out_glb: Path,
    seed: int,
    image: Path | None = None,
    views: dict[str, Path] | None = None,
) -> dict:
    t0 = time.time()
    if space == "2mv":
        # MV_MODE Space: views go in mv_image_*; a single-image run sends the front view only
        views = views or {"front": image}
        mv = {f"mv_image_{v}": handle_file(str(p)) for v, p in views.items()}
        # Shape only: the 2mv Space's /generation_all fails in its texture step ("Unknown format for
        # load: ply", Dec 8), so both 2mv arms are untextured and compared with each other only
        result = client.predict(
            caption=None, image=None, seed=seed, randomize_seed=False, api_name="/shape_generation", **mv, **settings
        )
        inputs = {v: p.as_posix() for v, p in views.items()}
    else:
        result = client.predict(
            image=handle_file(str(image)), seed=seed, randomize_seed=False, api_name="/generation_all", **settings
        )
        inputs = {"image": image.as_posix()}
    mesh_path, all_outputs = _pick_glb(result)
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(mesh_path, out_glb)
    converted = make_vtk_compatible(out_glb)
    elapsed = time.time() - t0
    print(f"    Saved -> {out_glb} ({out_glb.stat().st_size / 1024:.1f} KB, {elapsed:.0f}s)")
    return {
        "space": SPACES[space],
        "endpoint": "/shape_generation" if space == "2mv" else "/generation_all",
        "inputs": inputs,
        "seed": seed,
        "settings": settings,
        "space_outputs": [Path(p).name for p in all_outputs],
        "kept_output": Path(mesh_path).name,
        "webp_textures_converted_to_png": converted,
        "seconds": round(elapsed, 1),
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Hunyuan3D via the official Hugging Face Spaces.")
    add_variant_args(parser, default_out=OUT_DIR, seed=True, views=True)
    parser.add_argument("--space", choices=sorted(SPACES), default="2.1", help="Default: %(default)s.")
    parser.add_argument("--no-rembg", action="store_true", help="check_box_rembg=False (skip background removal).")
    args = parser.parse_args()
    if args.views_dir is not None and args.space != "2mv":
        raise SystemExit("The Hunyuan3D-2.1 Space ignores multi-view inputs; use --space 2mv with --views-dir.")

    settings = dict(SETTINGS[args.space])
    if args.no_rembg:
        settings["check_box_rembg"] = False
    out_dir: Path = args.out_dir
    run_log = out_dir / "run_log.json"
    log = json.loads(run_log.read_text(encoding="utf-8")) if run_log.exists() else {}
    client = _connect(SPACES[args.space])
    for case in select_cases(args):
        out_glb = out_dir / f"{case.case_id}.glb"
        if out_glb.exists() and not args.overwrite:
            print(f"[skip] {out_glb} already exists")
            continue
        views = view_pngs(case, args)
        image = None if views is not None else input_png(case, args)
        what = ", ".join(views) if views is not None else str(image)
        print(f"\n[Hunyuan3D-{args.space}] {case.case_id} ({what}), seed {args.seed} ...")
        try:
            entry = run_case(client, args.space, settings, out_glb, args.seed, image=image, views=views)
        except Exception as exc:  # ZeroGPU quota / queue errors surface here
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            break
        entry["swap_left_right"] = bool(args.swap_left_right)
        log[case.case_id] = entry
        out_dir.mkdir(parents=True, exist_ok=True)
        run_log.write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
