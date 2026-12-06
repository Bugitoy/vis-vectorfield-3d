"""Step 1.2 / 2.2: Run Meshy Image-to-3D (API, Pro plan) on the pilot inputs.

Settings are pinned for a fair, reproducible benchmark and logged per case to
data/reconstructions/meshy/run_log.json:
  - ai_model "meshy-7.5" (pinned, not "latest", so a silent model upgrade can't change results)
  - textured (speed/direction color encodings matter for the viewer tasks), PBR on to match the
    Tripo runner's pbr=True, default meshy-7 texture model
  - should_remesh False (Meshy's highest-quality setting; remeshing would alter thin geometry)
  - image_enhancement False: keep the exact look of the scientific figure, no style processing

Cost: 30 credits per textured request, single- or multi-image (5 pilot cases = 150 credits of the
Pro plan's 1,000/month). Meshy has no seed parameter, so repeated runs measure its run-to-run spread.

Multi-image (--views-dir): POST /openapi/v1/multi-image-to-3d with 1-4 views, front first (Meshy
infers the other views' angles; their order does not matter), same pinned settings minus
model_type, which that endpoint does not take.

Requires MESHY_API_KEY in the environment or .env (API access needs a Meshy Pro plan or higher).

Usage:
    uv run python -m src.reconstruct.run_meshy            # all missing pilot cases
    uv run python -m src.reconstruct.run_meshy --case syn_swirl_vortex
    uv run python -m src.reconstruct.run_meshy --overwrite
    uv run python -m src.reconstruct.run_meshy --out-dir data/ablations/repeat2/meshy       # repeat run
    uv run python -m src.reconstruct.run_meshy --views-dir data/ablations/multiview_inputs         --out-dir data/ablations/multiview/meshy
    (variant options: src/reconstruct/variants.py)
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.reconstruct.pilot_cases import PILOT_FIVE
from src.reconstruct.run_tripo import load_dotenv_key
from src.reconstruct.variants import add_variant_args, input_png, select_cases, view_pngs

MESHY_BASE = "https://api.meshy.ai/openapi/v1/image-to-3d"
MESHY_MULTI_BASE = "https://api.meshy.ai/openapi/v1/multi-image-to-3d"
OUT_DIR = Path("data/reconstructions/meshy")
RUN_LOG = OUT_DIR / "run_log.json"

REQUEST_SETTINGS: dict = {
    "ai_model": "meshy-7.5",
    "model_type": "standard",
    "should_texture": True,
    "enable_pbr": True,
    "should_remesh": False,
    "image_enhancement": False,
    "target_formats": ["glb"],
}


def _data_uri(png_path: Path) -> str:
    b64 = base64.b64encode(png_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


MULTI_REQUEST_SETTINGS: dict = {k: v for k, v in REQUEST_SETTINGS.items() if k != "model_type"}


def _post(api_key: str, url: str, body: dict) -> str:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    resp = requests.post(url, headers=headers, json=body, timeout=120)
    if resp.status_code == 402:
        raise SystemExit(f"Meshy 402 Payment Required (API needs Pro, or credits ran out): {resp.text}")
    if not resp.ok:
        raise RuntimeError(f"Meshy task creation failed (HTTP {resp.status_code}): {resp.text[:500]}")
    return resp.json()["result"]


def create_task(api_key: str, png_path: Path) -> str:
    return _post(api_key, MESHY_BASE, {"image_url": _data_uri(png_path), **REQUEST_SETTINGS})


def create_multi_task(api_key: str, pngs: list[Path]) -> str:
    """Front view first; Meshy infers the angles of the others."""
    return _post(api_key, MESHY_MULTI_BASE, {"image_urls": [_data_uri(p) for p in pngs], **MULTI_REQUEST_SETTINGS})


def poll_and_download(api_key: str, task_id: str, out_glb: Path, poll_sec: float = 10.0, base: str = MESHY_BASE) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"}
    while True:
        resp = requests.get(f"{base}/{task_id}", headers=headers, timeout=60)
        resp.raise_for_status()
        task = resp.json()
        status = task.get("status", "UNKNOWN")
        print(f"    task={task_id} status={status} progress={task.get('progress', 0)}%")
        if status == "SUCCEEDED":
            glb_url = (task.get("model_urls") or {}).get("glb")
            if not glb_url:
                raise RuntimeError(f"Meshy task succeeded but returned no GLB URL: {task.get('model_urls')}")
            r = requests.get(glb_url, timeout=300)
            r.raise_for_status()
            out_glb.parent.mkdir(parents=True, exist_ok=True)
            out_glb.write_bytes(r.content)
            print(f"    Saved -> {out_glb} ({out_glb.stat().st_size / 1024:.1f} KB)")
            return task
        if status in {"FAILED", "CANCELED", "EXPIRED"}:
            raise RuntimeError(f"Meshy task {task_id} ended with status={status}: {task.get('task_error')}")
        time.sleep(poll_sec)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Meshy Image-to-3D API on the pilot inputs.")
    add_variant_args(parser, default_out=OUT_DIR, seed=False, views=True)
    args = parser.parse_args()

    api_key = load_dotenv_key("MESHY_API_KEY")
    if not api_key:
        raise SystemExit("MESHY_API_KEY not found in environment or .env (Meshy API access needs a Pro plan).")

    out_dir: Path = args.out_dir
    run_log = out_dir / "run_log.json"
    log = json.loads(run_log.read_text(encoding="utf-8")) if run_log.exists() else {}
    for case in select_cases(args):
        out_glb = out_dir / f"{case.case_id}.glb"
        if out_glb.exists() and not args.overwrite:
            print(f"[skip] {out_glb} already exists")
            continue
        views = view_pngs(case, args)
        t0 = time.time()
        if views is None:
            src = input_png(case, args)
            print(f"\n[Meshy API] {case.case_id} ({src}) ...")
            task_id = create_task(api_key, src)
            task = poll_and_download(api_key, task_id, out_glb)
            entry = {"endpoint": MESHY_BASE, "input_png": src.as_posix(), "settings": REQUEST_SETTINGS}
        else:
            print(f"\n[Meshy multi-image] {case.case_id} ({', '.join(views)}) ...")
            task_id = create_multi_task(api_key, list(views.values()))
            task = poll_and_download(api_key, task_id, out_glb, base=MESHY_MULTI_BASE)
            entry = {
                "endpoint": MESHY_MULTI_BASE,
                "input_pngs": {v: p.as_posix() for v, p in views.items()},
                "settings": MULTI_REQUEST_SETTINGS,
            }
        log[case.case_id] = {
            "task_id": task_id,
            **entry,
            "credits": task.get("credits") or task.get("credit_cost"),
            "seconds": round(time.time() - t0, 1),
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        run_log.write_text(json.dumps(log, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
