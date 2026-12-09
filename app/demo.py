"""Step 2.4: interactive explorer for the benchmark (local web app, Python standard library only).

Tabs:
  1. Figure search: query VIS30K by figure, uploaded image or text; DINOv2, SigLIP 2 and the hybrid
     side by side (alpha slider), with VIS30K typology labels and viewer-task labels as badges.
  2. 3D inspector: ground truth and every reconstruction of a case, aligned as the evaluation aligned
     them, spun together with one linked camera; metrics and task levels per run.
  3. Tasks and failures: the Pass / Degraded / Broken matrix, filterable, and the failure-to-task table.

Usage (from the repository root):
    uv run python app/demo.py                 # http://127.0.0.1:7860
    uv run python app/demo.py --open          # also open it in the default browser
    uv run python app/demo.py --prepare       # build the mesh cache for every run first (~25 min, else built on first view)

The server listens on 127.0.0.1 only. It shows VIS30K figures from the local copy (data/vis30k/), which
stays on this machine. Search encoders load from the local Hugging Face cache (no download); the first
image or text query takes ~20 s while they load, figure queries use the stored embeddings and are instant.
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import threading
import time
import traceback
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).resolve().parent / "static"
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("HF_HUB_OFFLINE", "1")  # never download model weights from the app
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from app.backend import MODEL_TXT, METRICS, TAG_TXT, TASK_TXT, TASKS, Catalog, Search, failure_table  # noqa: E402

MAX_UPLOAD = 15 * 1024 * 1024


class State:
    catalog: Catalog | None = None
    search: Search | None = None
    search_error: str | None = None
    search_lock = threading.Lock()

    @classmethod
    def get_search(cls) -> Search:
        with cls.search_lock:
            if cls.search is None and cls.search_error is None:
                try:
                    t = time.time()
                    cls.search = Search()
                    print(f"[search] index loaded in {time.time() - t:.1f}s")
                except Exception as exc:  # missing index files: the other tabs still work
                    cls.search_error = f"{type(exc).__name__}: {exc}"
            if cls.search is None:
                raise RuntimeError(f"search index unavailable ({cls.search_error})")
            return cls.search


class Handler(BaseHTTPRequestHandler):
    server_version = "VFDemo/1.0"

    def log_message(self, fmt: str, *args) -> None:  # quieter: errors only
        if args and str(args[1]).startswith(("4", "5")):
            sys.stderr.write(f"[{self.log_date_time_string()}] {fmt % args}\n")

    # ---- responses ---------------------------------------------------------------------------
    def _send(self, body: bytes, ctype: str, status: int = 200, cache: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: object, status: int = 200) -> None:
        self._send(json.dumps(obj, allow_nan=False, default=_jsonable).encode("utf-8"), "application/json", status)

    def _error(self, status: int, msg: str) -> None:
        self._json({"error": msg}, status)

    def _file(self, path: Path | None, cache: bool = True) -> None:
        if path is None or not path.is_file():
            return self._error(404, "not found")
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(path.read_bytes(), ctype, cache=cache)

    # ---- routing -----------------------------------------------------------------------------
    def do_GET(self) -> None:
        url = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        try:
            self._route_get(url.path, q)
        except KeyError as exc:
            self._error(404, f"unknown {exc.args[0] if exc.args else 'key'}")
        except Exception as exc:
            traceback.print_exc()
            self._error(500, f"{type(exc).__name__}: {exc}")

    def do_POST(self) -> None:
        url = urlparse(self.path)
        q = {k: v[-1] for k, v in parse_qs(url.query).items()}
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_UPLOAD:
            return self._error(413, "upload too large (15 MB max)")
        body = self.rfile.read(n) if n else b""
        try:
            if url.path == "/api/search/upload":
                s = State.get_search()
                return self._json(s.by_upload(body, _k(q), _alpha(q)))
            if url.path == "/api/search/text":
                text = json.loads(body or b"{}").get("text", "").strip()[:300]
                if not text:
                    return self._error(400, "empty query")
                return self._json(State.get_search().by_text(text, _k(q)))
            self._error(404, "unknown endpoint")
        except Exception as exc:
            traceback.print_exc()
            self._error(500, f"{type(exc).__name__}: {exc}")

    def _route_get(self, path: str, q: dict) -> None:
        cat = State.catalog
        if path in ("/", "/index.html"):
            return self._file(STATIC / "index.html", cache=False)
        if path.startswith("/static/"):
            p = (STATIC / path[len("/static/"):]).resolve()
            if STATIC.resolve() not in p.parents:
                return self._error(403, "forbidden")
            return self._file(p, cache=False)
        if path == "/api/meta":
            return self._json({"tasks": TASKS, "task_txt": TASK_TXT, "model_txt": MODEL_TXT, "tag_txt": TAG_TXT,
                               "metrics": [{"key": k, "label": lab, "fmt": f} for k, lab, f in METRICS]})
        if path == "/api/cases":
            return self._json(cat.case_list())
        if path == "/api/case":
            return self._json(cat.case_detail(_case(cat, q)))
        if path == "/api/mesh":
            cid = _case(cat, q)
            run = q.get("run", "gt")
            if run != "gt" and run not in cat.runs[cid]:
                return self._error(404, "unknown run")
            if run == "gt" and cat.cases[cid].gt_glb is None:
                return self._error(404, "no ground truth for a real figure")
            return self._file(cat.mesh_file(cid, run), cache=False)
        if path == "/api/input":
            return self._file(cat.input_path(_case(cat, q), q.get("run")))
        if path == "/api/sheet":
            cid = _case(cat, q)
            tag = q.get("tag", "baseline")
            if tag not in TAG_TXT:
                return self._error(404, "unknown tag")
            return self._file(cat.sheet_path(cid, tag))
        if path == "/api/tasks":
            return self._json({"rows": cat.task_rows(), "cases": {c["case_id"]: c["title"] for c in cat.case_list()},
                               "failures": failure_table()})
        if path == "/api/search/status":
            return self._json({"loaded": State.search is not None, "error": State.search_error,
                               "encoders_loaded": sorted(State.search._models) if State.search else []})
        if path == "/api/search/figure":
            s = State.get_search()
            iid = q.get("id", "").strip()
            if iid not in s.pos:
                return self._error(404, f"no VIS30K figure {iid!r}")
            return self._json(s.by_figure(iid, _k(q), _alpha(q), q.get("same_paper") == "1"))
        if path == "/api/search/random":
            s = State.get_search()
            return self._json({"id": s.random_flow()})
        if path == "/api/search/token":
            res = State.get_search().by_token(q.get("token", ""), _k(q), _alpha(q))
            return self._json(res) if res else self._error(404, "query expired: upload the image again")
        if path == "/api/search/presets":
            s = State.get_search()
            real = [(cid, m.get("image_id")) for cid, m in cat.real_meta.items()]
            return self._json([{"case_id": cid, **s.meta(s.pos[iid])} for cid, iid in real if iid in s.pos])
        if path == "/api/thumb":
            data = State.get_search().thumb(q.get("id", ""), int(q.get("size", 320)))
            return self._send(data, "image/jpeg", cache=True) if data else self._error(404, "no image")
        self._error(404, "unknown endpoint")


def _jsonable(o: object) -> object:
    if isinstance(o, Path):
        return str(o)
    if hasattr(o, "item"):
        return o.item()
    raise TypeError(type(o).__name__)


def _case(cat: Catalog, q: dict) -> str:
    cid = q.get("case", "")
    if cid not in cat.cases:
        raise KeyError(f"case {cid!r}")
    return cid


def _k(q: dict) -> int:
    try:
        return int(min(max(int(q.get("k", 10)), 1), 40))
    except ValueError:
        return 10


def _alpha(q: dict) -> float:
    try:
        return float(min(max(float(q.get("alpha", 0.5)), 0.0), 1.0))
    except ValueError:
        return 0.5


def prepare_all(cat: Catalog) -> None:
    jobs = [(cid, "gt") for cid, c in cat.cases.items() if c.gt_glb is not None and Path(c.gt_glb).exists()]
    jobs += [(cid, run) for cid, runs in cat.runs.items() for run in runs]
    t0 = time.time()
    for n, (cid, run) in enumerate(jobs, 1):
        t = time.time()
        cat.mesh_file(cid, run)
        print(f"[{n}/{len(jobs)}] {cid} {run} ({time.time() - t:.1f}s)", flush=True)
    print(f"Mesh cache ready: {len(jobs)} meshes in {time.time() - t0:.0f}s")


def main() -> None:
    ap = argparse.ArgumentParser(description="Interactive explorer for the 3D vector-field benchmark.")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--open", action="store_true", help="Open the app in the default browser.")
    ap.add_argument("--prepare", action="store_true", help="Build the mesh cache for every run, then serve.")
    ap.add_argument("--prepare-only", action="store_true", help="Build the mesh cache and exit.")
    ap.add_argument("--no-search", action="store_true", help="Do not preload the VIS30K search index.")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # progress lines show up promptly when logged to a file

    t = time.time()
    State.catalog = Catalog()
    n_runs = sum(len(r) for r in State.catalog.runs.values())
    print(f"[catalog] {len(State.catalog.cases)} cases, {n_runs} scored reconstructions ({time.time() - t:.1f}s)")
    if args.prepare or args.prepare_only:
        prepare_all(State.catalog)
        if args.prepare_only:
            return
    if not args.no_search:  # load the 300 MB index in the background so the first search is quick
        threading.Thread(target=lambda: _try(State.get_search), daemon=True).start()

    srv = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    srv.daemon_threads = True
    url = f"http://127.0.0.1:{args.port}"
    print(f"Serving {url}  (Ctrl+C to stop)")
    if args.open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        srv.server_close()


def _try(fn) -> None:
    try:
        fn()
    except Exception as exc:
        print(f"[search] not available: {exc}")


if __name__ == "__main__":
    main()
