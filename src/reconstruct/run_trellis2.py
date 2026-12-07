"""Step 1.2 / 2.2: Run TRELLIS.2 (open-weight) through the official microsoft/TRELLIS.2 Hugging Face Space.

Mirrors the Space's own web flow: /start_session -> /preprocess_image (background removal + crop)
-> /generate_glb, with a FIXED seed and the Space's default sampler settings so runs are
reproducible. Each run's settings are logged to <out-dir>/run_log.json.

The Space runs on shared ZeroGPU hardware with a per-user daily GPU quota. Anonymous calls get
the smallest quota; set HF_TOKEN in .env (a free Hugging Face read token) for a larger one.
TRELLIS.2 is single-image only (no multi-view input in the model or the Space).

Usage:
    uv run python -m src.reconstruct.run_trellis2            # all missing pilot cases
    uv run python -m src.reconstruct.run_trellis2 --case syn_swirl_vortex
    uv run python -m src.reconstruct.run_trellis2 --overwrite
    uv run python -m src.reconstruct.run_trellis2 --seed 43 --out-dir data/ablations/seed43/trellis2
    uv run python -m src.reconstruct.run_trellis2 --resolution 1536 --out-dir data/ablations/settings/trellis2_res1536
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
from src.reconstruct.variants import add_variant_args, input_png, select_cases

SPACE_ID = "microsoft/TRELLIS.2"
OUT_DIR = Path("data/reconstructions/trellis2")

SEED = 42
RESOLUTION = "1024"  # Space default; '1536' is slower and burns more ZeroGPU quota


def _connect() -> Client:
    token = load_dotenv_key("HF_TOKEN")
    return Client(SPACE_ID, token=token or None, verbose=False)


def run_case(client: Client, input_png: Path, out_glb: Path, seed: int = SEED, resolution: str = RESOLUTION) -> dict:
    t0 = time.time()
    client.predict(api_name="/start_session")
    pre = client.predict(handle_file(str(input_png)), api_name="/preprocess_image")
    pre_path = pre["path"] if isinstance(pre, dict) else pre
    glb_tmp = client.predict(
        image=handle_file(str(pre_path)),
        seed=seed,
        resolution=resolution,
        api_name="/generate_glb",
    )
    glb_path = glb_tmp["value"] if isinstance(glb_tmp, dict) and "value" in glb_tmp else glb_tmp
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(glb_path, out_glb)
    # The Space writes WebP textures (required EXT_texture_webp), which VTK cannot import
    converted = make_vtk_compatible(out_glb)
    elapsed = time.time() - t0
    print(f"    Saved -> {out_glb} ({out_glb.stat().st_size / 1024:.1f} KB, {elapsed:.0f}s)")
    return {
        "space": SPACE_ID,
        "input_png": input_png.as_posix(),
        "seed": seed,
        "resolution": resolution,
        "sampler_settings": "Space defaults",
        "preprocess": "Space /preprocess_image",
        "webp_textures_converted_to_png": converted,
        "seconds": round(elapsed, 1),
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TRELLIS.2 via the microsoft/TRELLIS.2 HF Space.")
    add_variant_args(parser, default_out=OUT_DIR, seed=True, views=False)
    parser.add_argument("--resolution", choices=["512", "1024", "1536"], default=RESOLUTION, help="Default: %(default)s.")
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    run_log = out_dir / "run_log.json"
    log = json.loads(run_log.read_text(encoding="utf-8")) if run_log.exists() else {}
    client = _connect()
    for case in select_cases(args):
        out_glb = out_dir / f"{case.case_id}.glb"
        if out_glb.exists() and not args.overwrite:
            print(f"[skip] {out_glb} already exists")
            continue
        src = input_png(case, args)
        print(f"\n[TRELLIS.2] {case.case_id} ({src}), seed {args.seed}, resolution {args.resolution} ...")
        try:
            log[case.case_id] = run_case(client, src, out_glb, seed=args.seed, resolution=args.resolution)
        except Exception as exc:  # ZeroGPU quota / queue errors surface here
            print(f"    FAILED: {type(exc).__name__}: {exc}")
            break
        run_log.write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
