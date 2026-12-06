"""Step 1.2 / 2.2: Stage pilot input images and optionally run Tripo 3D API generation.

Two workflows supported:
  1. Web / manual drop-in (default, zero API setup needed):
       uv run python -m src.reconstruct.run_tripo --prepare-batch
     Copies all 5 pilot PNGs into data/pilot_inputs/ so you can upload them directly to
     Tripo web, Meshy free web tier, and TRELLIS.2 HF Space, saving outputs as:
       data/reconstructions/<model>/<case_id>.glb

  2. Automated Tripo API runner (uses TRIPO_API_KEY env var or .env file):
       uv run python -m src.reconstruct.run_tripo --run
       uv run python -m src.reconstruct.run_tripo --run --seed 43 --out-dir data/ablations/seed43/tripo
       uv run python -m src.reconstruct.run_tripo --run --views-dir data/ablations/multiview_inputs \
           --out-dir data/ablations/multiview/tripo         # front/left/back/right -> multiview-to-model
     Uploads each missing pilot PNG to the Tripo v3 API (POST /v3/files), creates an
     image-to-model task with a PINNED model and fixed model/texture seeds, polls
     GET /v3/tasks/{id}, and downloads output.model_url into
     data/reconstructions/tripo/<case_id>.glb. Settings, task id and credits used are logged
     to data/reconstructions/tripo/run_log.json. Output URLs expire after ~7 days.
     Variant options (seed, output folder, input override, multi-view) are in
     src/reconstruct/variants.py. Cost: $0.30 per textured task, single- or multi-view.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from src.reconstruct.pilot_cases import PILOT_FIVE
from src.reconstruct.variants import add_variant_args, input_png, select_cases, view_pngs

TRIPO_BASE = "https://openapi.tripo3d.ai/v3"
TRIPO_MODEL = "v3.1-20260211"  # pinned; the v2 API / v2.5 model used for the first pilot run is retired
SEED = 42
REQUEST_SETTINGS = {"texture": True, "pbr": True, "texture_quality": "standard"}
RUN_LOG_NAME = "run_log.json"
PILOT_INPUTS_DIR = Path("data/pilot_inputs")
TRIPO_OUT_DIR = Path("data/reconstructions/tripo")


def load_dotenv_key(var_name: str) -> str | None:
    val = os.environ.get(var_name)
    if val:
        return val.strip()
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == var_name:
                return v.strip().strip('"').strip("'")
    return None


def prepare_batch() -> None:
    PILOT_INPUTS_DIR.mkdir(parents=True, exist_ok=True)
    for model in ("tripo", "meshy", "trellis2"):
        (Path("data/reconstructions") / model).mkdir(parents=True, exist_ok=True)

    print(f"Staging {len(PILOT_FIVE)} Pass 1 pilot input PNGs -> {PILOT_INPUTS_DIR}/")
    for case in PILOT_FIVE:
        if not case.input_png.exists():
            raise FileNotFoundError(f"Missing input image for {case.case_id}: {case.input_png}")
        dst = PILOT_INPUTS_DIR / f"{case.case_id}.png"
        shutil.copy2(case.input_png, dst)
        print(f"  [{case.kind:9s}] {dst.as_posix()}  ({case.description})")

    print("\nDrop reconstructed .glb meshes into:")
    for model in ("tripo", "meshy", "trellis2"):
        print(f"  data/reconstructions/{model}/<case_id>.glb")
    print("\nThen check status anytime with:")
    print("  uv run python -m src.reconstruct.verify_meshes")


def _check(resp: requests.Response, what: str) -> dict:
    try:
        payload = resp.json()
    except ValueError:
        resp.raise_for_status()
        raise
    if resp.status_code != 200 or payload.get("code", 0) != 0:
        raise RuntimeError(f"Tripo {what} error (HTTP {resp.status_code}): {payload}")
    return payload["data"]


def tripo_balance(api_key: str) -> dict:
    resp = requests.get(f"{TRIPO_BASE}/account/balance", headers={"Authorization": f"Bearer {api_key}"}, timeout=30)
    return _check(resp, "balance")


def tripo_upload_image(api_key: str, img_path: Path) -> str:
    with img_path.open("rb") as f:
        resp = requests.post(
            f"{TRIPO_BASE}/files",
            headers={"Authorization": f"Bearer {api_key}"},
            files={"file": (img_path.name, f, "image/png")},
            timeout=60,
        )
    return _check(resp, "upload")["file_token"]


def _post_task(api_key: str, endpoint: str, body: dict) -> str:
    resp = requests.post(
        f"{TRIPO_BASE}/generation/{endpoint}",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json=body,
        timeout=60,
    )
    return _check(resp, "task creation")["task_id"]


def tripo_create_task(api_key: str, file_token: str, model: str = TRIPO_MODEL, seed: int = SEED) -> str:
    body = {"input": file_token, "model": model, "model_seed": seed, "texture_seed": seed, **REQUEST_SETTINGS}
    return _post_task(api_key, "image-to-model", body)


def tripo_create_multiview_task(api_key: str, view_tokens: dict[str, str], model: str = TRIPO_MODEL, seed: int = SEED) -> str:
    """multiview-to-model, view-key form: [{"front": tok}, {"left": tok}, ...]; front is required."""
    inputs = [{view: tok} for view, tok in view_tokens.items()]
    body = {"inputs": inputs, "model": model, "model_seed": seed, "texture_seed": seed, **REQUEST_SETTINGS}
    return _post_task(api_key, "multiview-to-model", body)


def tripo_poll_and_download(api_key: str, task_id: str, out_glb: Path, poll_sec: float = 3.0) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"}
    last = None
    while True:
        resp = requests.get(f"{TRIPO_BASE}/tasks/{task_id}", headers=headers, timeout=30)
        if resp.status_code == 429:
            time.sleep(float(resp.headers.get("Retry-After", 5)))
            continue
        data = _check(resp, "task query")
        status = data.get("status", "unknown")
        if (status, data.get("progress")) != last:
            print(f"    task={task_id} status={status} progress={data.get('progress', 0)}%")
            last = (status, data.get("progress"))
        if status == "success":
            model_url = (data.get("output") or {}).get("model_url")
            if not model_url:
                raise RuntimeError(f"Tripo succeeded but output has no model_url: {data}")
            r = requests.get(model_url, timeout=300)
            r.raise_for_status()
            out_glb.parent.mkdir(parents=True, exist_ok=True)
            out_glb.write_bytes(r.content)
            print(f"    Saved -> {out_glb} ({out_glb.stat().st_size / 1024:.1f} KB)")
            return data
        if status in {"failed", "cancelled", "banned", "expired", "unknown"}:
            raise RuntimeError(f"Tripo task {task_id} ended with status={status}: {data}")
        time.sleep(poll_sec)


def run_tripo_api(args: argparse.Namespace) -> None:
    api_key = load_dotenv_key("TRIPO_API_KEY")
    if not api_key:
        raise SystemExit(
            "TRIPO_API_KEY not found in environment or .env.\n"
            "Either set TRIPO_API_KEY in .env and re-run --run, or use --prepare-batch "
            "to upload data/pilot_inputs/*.png via Tripo's web app."
        )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / RUN_LOG_NAME
    log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
    bal = tripo_balance(api_key)
    print(f"[Tripo] balance: {bal.get('balance')} credits (${bal.get('balance_amount')}), model={args.model}")

    for case in select_cases(args):
        out_glb = out_dir / f"{case.case_id}.glb"
        if out_glb.exists() and not args.overwrite:
            print(f"[skip] {out_glb} already exists")
            continue
        views = view_pngs(case, args)
        t0 = time.time()
        if views is None:
            src = input_png(case, args)
            print(f"\n[Tripo v3] Submitting {case.case_id} ({src}), seed {args.seed} ...")
            task_id = tripo_create_task(api_key, tripo_upload_image(api_key, src), model=args.model, seed=args.seed)
            endpoint, inputs = "image-to-model", {"image": src.as_posix()}
        else:
            print(f"\n[Tripo v3 multiview] Submitting {case.case_id} ({', '.join(views)}), seed {args.seed} ...")
            tokens = {v: tripo_upload_image(api_key, p) for v, p in views.items()}
            task_id = tripo_create_multiview_task(api_key, tokens, model=args.model, seed=args.seed)
            endpoint, inputs = "multiview-to-model", {v: p.as_posix() for v, p in views.items()}
        data = tripo_poll_and_download(api_key, task_id, out_glb)
        log[case.case_id] = {
            "api": f"{TRIPO_BASE}/generation/{endpoint}",
            "task_id": task_id,
            "model": args.model,
            "model_seed": args.seed,
            "texture_seed": args.seed,
            "settings": REQUEST_SETTINGS,
            "inputs": inputs,
            "swap_left_right": bool(getattr(args, "swap_left_right", False)),
            "credits_consumed": data.get("credits_consumed"),
            "cost_amount": data.get("cost_amount"),
            "seconds": round(time.time() - t0, 1),
            "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        log_path.write_text(json.dumps(log, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage Pass 1 pilot inputs or run Tripo API.")
    parser.add_argument("--prepare-batch", action="store_true", help="Copy 5 pilot PNGs into data/pilot_inputs/.")
    parser.add_argument("--run", action="store_true", help="Run Tripo OpenAPI on all missing pilot PNGs.")
    parser.add_argument("--model", type=str, default=TRIPO_MODEL, help="Pinned Tripo v3 model (default: %(default)s).")
    add_variant_args(parser, default_out=TRIPO_OUT_DIR, seed=True, views=True)
    args = parser.parse_args()

    if not args.prepare_batch and not args.run:
        args.prepare_batch = True
    if args.prepare_batch:
        prepare_batch()
    if args.run:
        run_tripo_api(args)


if __name__ == "__main__":
    main()
