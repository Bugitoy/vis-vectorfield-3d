"""Data layer of the Step 2.4 demo app (app/demo.py).

Three parts, one per tab:
  Catalog   benchmark cases, every scored reconstruction (baseline and variant runs), their metrics and
            task-matrix cells, and meshes prepared for the browser viewer: aligned to the ground truth
            exactly as src/eval/evaluate_3d.py aligned them, normalised to the unit sphere, texture baked
            to vertex colours and decimated to MAX_FACES, cached under data/app_cache/ (gitignored).
            Synthetic runs reuse the pose stored in the eval tables; the eval tables do not store the
            pose of real-figure runs, so the app recomputes it once with the evaluator's own
            align_real_figure_mesh (DINOv2, local cache) and caches it.
  Search    the full VIS30K index (data/embeddings/full_*.npy): query by figure, uploaded image or text,
            ranked by DINOv2, SigLIP 2 and their alpha-weighted hybrid. The models load on first use, from
            the local Hugging Face cache only (no download).
  Tasks     the task matrices and the failure-to-task table, for the explorer.

Everything is read from files the pipeline already wrote; the app writes only its mesh cache.
"""

from __future__ import annotations

import hashlib
import io
import json
import secrets
import struct
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "app_cache" / "meshes"
REAL_ALIGN = ROOT / "data" / "app_cache" / "real_alignment.json"
MAX_FACES = 300_000
MESH_MAGIC = b"VFM1"

# (tag, eval table); the first table that has a (tag, label, case) row wins
EVAL_TABLES = [
    ("baseline", "results/3d_eval_full.csv"),
    ("baseline", "results/3d_eval_metrics.csv"),
    ("multiview", "results/ablations/3d_eval_multiview.csv"),
    ("cleaned", "results/ablations/3d_eval_cleaned.csv"),
    ("noclutter", "results/ablations/3d_eval_noclutter.csv"),
    ("flat", "results/ablations/3d_eval_flat.csv"),
    ("seeds", "results/ablations/3d_eval_seeds.csv"),
    ("settings", "results/ablations/3d_eval_settings.csv"),
]
TAG_TXT = {
    "baseline": "Single view", "multiview": "Four input views", "cleaned": "Cleaned input",
    "noclutter": "Clutter removed", "flat": "Flat shading", "seeds": "Other seeds", "settings": "No background removal",
}
MODELS = ["tripo", "meshy", "trellis2", "hunyuan3d"]
MODEL_TXT = {"tripo": "Tripo v3", "meshy": "Meshy 7.5", "trellis2": "TRELLIS.2", "hunyuan3d": "Hunyuan3D-2.1"}
TASKS = ["critical_point_detection", "critical_point_classification", "advection", "swirl", "speed", "depth_occlusion"]
TASK_TXT = {
    "critical_point_detection": "CP detection", "critical_point_classification": "CP classification",
    "advection": "Advection", "swirl": "Swirl", "speed": "Speed", "depth_occlusion": "Depth / occlusion",
}
GT_TASK_KEY = {"advection_tracking": "advection", "swirling_detection": "swirl", "speed_comparison": "speed"}
METRICS = [  # (column, label, format)
    ("thickness_vs_gt", "Thickness vs. GT", "{:.2f}x"),
    ("relative_bloat_surface", "Surface bloat", "{:.2f}x"),
    ("n_components", "Pieces", "{:.0f}"),
    ("best_dilated_voxel_iou", "Voxel IoU", "{:.2f}"),
    ("front_score", "Front match", "{:.2f}"),
    ("dinov2_front_0", "DINOv2 front", "{:.2f}"),
    ("dinov2_novel_mean", "DINOv2 unseen views", "{:.2f}"),
]


def _model_of(label: str) -> str:
    for m in MODELS:
        if label == m or label.startswith(m + "_"):
            return m
    return label


def _num(v: object) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(f) else f


# --------------------------------------------------------------------------------------------------
# Catalog: cases, runs, metrics, meshes
# --------------------------------------------------------------------------------------------------
class Catalog:
    def __init__(self) -> None:
        from src.reconstruct.pilot_cases import benchmark_cases

        self.cases = {c.case_id: c for c in benchmark_cases()}
        real = yaml.safe_load((ROOT / "configs/real_figures.yaml").read_text(encoding="utf-8"))["figures"]
        self.real_meta = {f["case_id"]: f for f in real}
        self.runs: dict[str, dict[str, dict]] = {cid: {} for cid in self.cases}
        for tag, rel in EVAL_TABLES:
            p = ROOT / rel
            if not p.exists():
                continue
            for r in pd.read_csv(p).to_dict("records"):
                cid, label = r["case_id"], r["model"]
                run_id = f"{tag}/{label}"
                if cid not in self.runs or run_id in self.runs[cid]:
                    continue
                glb = ROOT / str(r["recon_glb"])
                if not glb.exists():
                    continue
                self.runs[cid][run_id] = {
                    "run_id": run_id, "tag": tag, "tag_txt": TAG_TXT[tag], "label": label, "model": _model_of(label),
                    "glb": glb, "euler": _euler(r.get("align_rot_euler_xyz_deg")),
                    "alignment": str(r.get("alignment_mode") or ""),
                    "metrics": {k: _num(r.get(k)) for k, _, _ in METRICS} | {"gt_n_components": _num(r.get("gt_n_components"))},
                    "input_png": str(r.get("input_png") or ""),
                    "front_vs_input": _num(r.get("dinov2_front_vs_input")),
                }
        for runs in self.runs.values():  # real figures: front similarity is against the input image, not a GT render
            for r in runs.values():
                if r["metrics"]["dinov2_front_0"] is None:
                    r["metrics"]["dinov2_front_0"] = r.pop("front_vs_input", None)
                r.pop("front_vs_input", None)
        self.matrix = self._load_matrix()
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()
        self._dino = None

    # ---- task matrix -------------------------------------------------------------------------
    def _load_matrix(self) -> pd.DataFrame:
        full = pd.read_csv(ROOT / "results/figure_task_matrix_full.csv")
        pilot = pd.read_csv(ROOT / "results/figure_task_matrix.csv")
        have = set(zip(full["tag"], full["label"], full["case_id"]))
        extra = pilot[[(t, lab, c) not in have for t, lab, c in zip(pilot["tag"], pilot["label"], pilot["case_id"])]]
        return pd.concat([full, extra], ignore_index=True).fillna("")

    def task_rows(self) -> list[dict]:
        return self.matrix[["case_id", "kind", "tag", "label", "model", "variant", "task", "level", "basis",
                            "evidence", "reason", "seed_levels"]].to_dict("records")

    # ---- cases ---------------------------------------------------------------------------------
    def case_list(self) -> list[dict]:
        out = []
        for cid, c in self.cases.items():
            runs = self.runs[cid]
            out.append({
                "case_id": cid, "kind": c.kind, "title": self._title(cid), "n_runs": len(runs),
                "models": sorted({r["model"] for r in runs.values()}, key=lambda m: MODELS.index(m) if m in MODELS else 9),
            })
        return out

    def _title(self, cid: str) -> str:
        c = self.cases[cid]
        if c.kind == "real":
            meta = self.real_meta.get(cid, {})
            return f"{meta.get('image_id', '')} · {meta.get('encoding', '')}".strip(" ·")
        tj = ROOT / "data/synthetic_gt" / cid / "tasks_gt.json"
        if tj.exists():
            return json.loads(tj.read_text(encoding="utf-8")).get("title", cid)
        return c.description

    def case_detail(self, cid: str) -> dict:
        c = self.cases[cid]
        detail: dict = {"case_id": cid, "kind": c.kind, "title": self._title(cid), "description": c.description,
                        "has_gt": c.gt_glb is not None and Path(c.gt_glb).exists(), "tasks_text": {}, "notes": ""}
        if c.kind == "synthetic":
            tj = ROOT / "data/synthetic_gt" / cid / "tasks_gt.json"
            if tj.exists():
                d = json.loads(tj.read_text(encoding="utf-8"))
                t = d.get("forsberg_chen_laidlaw_2009_tasks", {})
                detail["tasks_text"] = {GT_TASK_KEY.get(k, k): v for k, v in t.items()} if isinstance(t, dict) else {}
                if d.get("depth_occlusion_check"):
                    detail["tasks_text"]["depth_occlusion"] = d["depth_occlusion_check"]
                detail["notes"] = d.get("expected_challenge", "")
                detail["encoding"] = d.get("encoding", "")
        else:
            meta = self.real_meta.get(cid, {})
            detail["notes"] = meta.get("reason", "")
            detail["encoding"] = meta.get("encoding", "")
            detail["clutter"] = meta.get("clutter", "")
        m = self.matrix[self.matrix["case_id"] == cid]
        runs = []
        for run_id, r in self.runs[cid].items():
            cells = m[(m["tag"] == r["tag"]) & (m["label"] == r["label"])]
            runs.append({
                "run_id": run_id, "tag": r["tag"], "tag_txt": r["tag_txt"], "label": r["label"], "model": r["model"],
                "model_txt": MODEL_TXT.get(r["model"], r["model"]), "alignment": r["alignment"], "metrics": r["metrics"],
                "own_input": bool(r["input_png"]) and (ROOT / r["input_png"]).resolve() != (ROOT / c.input_png).resolve(),
                "levels": {row["task"]: {"level": row["level"], "why": row["reason"] or row["evidence"]}
                           for row in cells.to_dict("records")},
            })
        detail["runs"] = runs
        detail["sheets"] = sorted({r["tag"] for r in self.runs[cid].values() if self.sheet_path(cid, r["tag"])})
        return detail

    def input_path(self, cid: str, run_id: str | None = None) -> Path | None:
        if run_id and run_id in self.runs.get(cid, {}):
            p = ROOT / self.runs[cid][run_id]["input_png"]
            if p.exists() and p.suffix.lower() == ".png":
                return p
        p = ROOT / self.cases[cid].input_png
        return p if p.exists() else None

    def sheet_path(self, cid: str, tag: str) -> Path | None:
        base = ROOT / "results/figures"
        p = base / f"multiview_{cid}.png" if tag == "baseline" else base / "ablations" / tag / f"multiview_{cid}.png"
        return p if p.exists() else None

    # ---- meshes ------------------------------------------------------------------------------
    def _lock(self, key: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(key, threading.Lock())

    def rotation(self, cid: str, run_id: str) -> np.ndarray:
        """The pose the evaluation used for this run (3x3, applied to the raw mesh's vertices)."""
        from scipy.spatial.transform import Rotation

        if run_id == "gt":
            return np.eye(3)
        r = self.runs[cid][run_id]
        if r["euler"] is not None:
            return Rotation.from_euler("xyz", r["euler"], degrees=True).as_matrix()
        return self._real_rotation(cid, run_id)

    def _real_rotation(self, cid: str, run_id: str) -> np.ndarray:
        r = self.runs[cid][run_id]
        mtime = r["glb"].stat().st_mtime
        with self._lock("real_alignment"):  # one DINOv2 sweep at a time
            cache = json.loads(REAL_ALIGN.read_text(encoding="utf-8")) if REAL_ALIGN.exists() else {}
            hit = cache.get(f"{cid}/{run_id}")
            if hit and hit["glb_mtime"] == mtime:
                return np.asarray(hit["rot"], dtype=np.float64)
            rot, info = self._align_real(cid, r)
            cache[f"{cid}/{run_id}"] = {"glb_mtime": mtime, "rot": np.round(rot, 6).tolist(),
                                        "alignment_mode": info["alignment_mode"],
                                        "best_front_align_score": info.get("best_front_align_score")}
            REAL_ALIGN.parent.mkdir(parents=True, exist_ok=True)
            REAL_ALIGN.write_text(json.dumps(cache, indent=1), encoding="utf-8")
            return rot

    def _align_real(self, cid: str, r: dict) -> tuple[np.ndarray, dict]:
        """Rerun the evaluator's real-figure alignment with its own settings and manual overrides."""
        from src.eval.evaluate_3d import load_alignment_overrides
        from src.eval.multiview_render import align_real_figure_mesh

        cfg = yaml.safe_load((ROOT / "configs/benchmark.yaml").read_text(encoding="utf-8"))
        if self._dino is None:
            self._dino = _DinoScorer(cfg["similarity"]["models"]["dinov2"])
        inp = ROOT / r["input_png"] if r["input_png"] else ROOT / self.cases[cid].input_png
        return align_real_figure_mesh(
            recon_glb=r["glb"], input_png=inp,
            dino_embed_fn=self._dino.embed_dinov2, dino_patch_fn=self._dino.embed_dinov2_patches,
            override_rot=load_alignment_overrides(ROOT / "configs/alignment_overrides.json").get(f"{r['label']}/{cid}"),
            tie_tol=float(cfg["evaluation"]["alignment_tie_tolerance"]),
            fine_sweep=list(cfg["evaluation"]["fine_sweep_degrees"]),
            align_size=tuple(cfg["benchmark"]["align_render_size"]),
        )

    def mesh_file(self, cid: str, run_id: str) -> Path:
        """Prepared mesh for the viewer ('gt' = the ground truth), built on first request."""
        glb = Path(self.cases[cid].gt_glb) if run_id == "gt" else self.runs[cid][run_id]["glb"]
        rot = self.rotation(cid, run_id)
        tag = hashlib.sha1(np.round(rot, 4).tobytes()).hexdigest()[:8]  # a changed pose rebuilds the mesh
        key = f"{cid}__{run_id.replace('/', '__')}__{tag}"
        out = CACHE / f"{key}.bin"
        with self._lock(key):
            if not (out.exists() and out.stat().st_mtime >= glb.stat().st_mtime):
                CACHE.mkdir(parents=True, exist_ok=True)
                data = prepare_mesh(glb, rot)
                tmp = out.with_suffix(".tmp")
                tmp.write_bytes(data)
                tmp.replace(out)
        return out


def _euler(v: object) -> list[float] | None:
    """'0.0 -90.0 0.0' -> [0, -90, 0]; None where the table stores no pose (real figures)."""
    try:
        a = [float(x) for x in str(v).split()]
    except ValueError:
        return None
    return a if len(a) == 3 else None


class _DinoScorer:
    """DINOv2 only, with the evaluator's own embedding code (VisionScorer also loads SigLIP 2)."""

    def __init__(self, model_id: str) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        from src.eval.evaluate_3d import VisionScorer

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.dino_dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.dino_proc = AutoImageProcessor.from_pretrained(model_id, local_files_only=True)
        self.dino_model = AutoModel.from_pretrained(model_id, dtype=self.dino_dtype, local_files_only=True).to(self.device).eval()
        self.embed_dinov2 = VisionScorer.embed_dinov2.__get__(self)
        self.embed_dinov2_patches = VisionScorer.embed_dinov2_patches.__get__(self)


def _vertex_colors(mesh) -> np.ndarray:
    n = len(mesh.vertices)
    vis = mesh.visual
    try:
        if vis.kind in ("vertex", "face"):  # ColorVisuals derive vertex colours from face colours
            return np.asarray(vis.vertex_colors)[:, :3].astype(np.uint8)
        if vis.kind == "texture":
            return np.asarray(vis.to_color().vertex_colors)[:, :3].astype(np.uint8)
    except Exception:  # an odd material: fall back to its base colour, else grey
        try:
            c = np.asarray(vis.material.main_color)[:3]
            return np.tile(c.astype(np.uint8), (n, 1))
        except Exception:
            pass
    return np.full((n, 3), 190, dtype=np.uint8)


def _decimate(pts: np.ndarray, faces: np.ndarray, cols: np.ndarray, target: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import vtk
    from vtk.util import numpy_support as ns

    poly = vtk.vtkPolyData()
    vp = vtk.vtkPoints()
    vp.SetData(ns.numpy_to_vtk(np.ascontiguousarray(pts, dtype=np.float64), deep=True))
    poly.SetPoints(vp)
    cells = vtk.vtkCellArray()
    cells.SetData(ns.numpy_to_vtkIdTypeArray(np.arange(0, 3 * len(faces) + 1, 3, dtype=np.int64), deep=True),
                  ns.numpy_to_vtkIdTypeArray(np.ascontiguousarray(faces, dtype=np.int64).ravel(), deep=True))
    poly.SetPolys(cells)
    sc = ns.numpy_to_vtk(np.ascontiguousarray(cols, dtype=np.float32), deep=True)
    sc.SetName("rgb")
    poly.GetPointData().SetScalars(sc)
    dec = vtk.vtkQuadricDecimation()
    dec.SetInputData(poly)
    dec.SetTargetReduction(1.0 - target / len(faces))
    dec.VolumePreservationOn()
    dec.AttributeErrorMetricOn()
    dec.ScalarsAttributeOn()
    dec.SetScalarsWeight(1e-4)
    dec.Update()
    o = dec.GetOutput()
    p2 = ns.vtk_to_numpy(o.GetPoints().GetData()).astype(np.float32)
    f2 = ns.vtk_to_numpy(o.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    c2 = np.clip(ns.vtk_to_numpy(o.GetPointData().GetScalars()), 0, 255).astype(np.uint8)
    return p2, f2, c2


def prepare_mesh(glb: Path, rot: np.ndarray) -> bytes:
    """Load, align (rotate, then centre on the rotated bbox and scale to the unit sphere, as
    GLBSceneRenderer.set_rotation does), bake colours, decimate, pack for app/static/viewer.js."""
    import trimesh

    mesh = trimesh.load(glb, force="mesh")
    cols = _vertex_colors(mesh)
    pts = np.asarray(mesh.vertices, dtype=np.float64) @ rot.T
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    pts = (pts - center) / max(float(np.linalg.norm(pts - center, axis=1).max()), 1e-9)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) > MAX_FACES:
        pts, faces, cols = _decimate(pts, faces, cols, MAX_FACES)
    pts = np.ascontiguousarray(pts, dtype=np.float32)
    cols = np.ascontiguousarray(cols, dtype=np.uint8)
    pad = (-cols.nbytes) % 4
    return b"".join([
        MESH_MAGIC, struct.pack("<II", len(pts), len(faces)), pts.tobytes(), cols.tobytes(), b"\0" * pad,
        np.ascontiguousarray(faces, dtype=np.uint32).tobytes(),
    ])


# --------------------------------------------------------------------------------------------------
# Search over the full VIS30K index
# --------------------------------------------------------------------------------------------------
LABEL_TASKS = ["cp", "adv", "swirl", "speed", "depth"]


class Search:
    def __init__(self) -> None:
        cfg = yaml.safe_load((ROOT / "configs/benchmark.yaml").read_text(encoding="utf-8"))
        self.model_ids = cfg["similarity"]["models"]
        man = pd.read_parquet(ROOT / "data/vis30k/manifest_full.parquet")
        ids = json.loads((ROOT / "data/embeddings/full_ids.json").read_text(encoding="utf-8"))
        man = man.set_index("image_id").loc[ids].reset_index()  # embedding row order
        self.df = man
        self.pos = {i: k for k, i in enumerate(ids)}
        self.emb = {}
        for name in ("dinov2", "siglip2"):
            e = np.load(ROOT / f"data/embeddings/full_{name}.npy").astype(np.float32)
            self.emb[name] = e / np.linalg.norm(e, axis=1, keepdims=True)
        self.paper = man["paper_doi"].fillna("").where(man["paper_doi"].fillna("") != "", man["paper_title"]).to_numpy()
        lab_p = ROOT / "configs/vis30k_task_labels.yaml"
        self.labels = yaml.safe_load(lab_p.read_text(encoding="utf-8")) if lab_p.exists() else {}
        self.flow_idx = np.where(man["is_flow_candidate"].to_numpy())[0]
        self._models: dict[str, tuple] = {}
        self._model_lock = threading.Lock()
        self._queries: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._thumbs: OrderedDict[tuple[str, int], bytes] = OrderedDict()
        self._thumb_lock = threading.Lock()

    # ---- metadata ----------------------------------------------------------------------------
    def meta(self, i: int) -> dict:
        r = self.df.iloc[i]
        iid = r["image_id"]
        lab = self.labels.get(iid)
        return {
            "image_id": iid, "title": r["paper_title"], "year": int(r["year"]), "venue": r["conference"],
            "encodings": [str(x) for x in (r["encoding_types"] if r["encoding_types"] is not None else [])],
            "dims": [str(x) for x in (r["dim_types"] if r["dim_types"] is not None else [])],
            "flow_paper": bool(r["is_flow_candidate"]),
            "tasks": None if lab is None else {"vf": int(lab.get("vf", 0)), "enc": lab.get("enc", ""),
                                               **{t: int(lab.get(t, 0)) if lab.get("vf") else 0 for t in LABEL_TASKS}},
        }

    def thumb(self, image_id: str, size: int = 320) -> bytes | None:
        if image_id not in self.pos:
            return None
        size = int(min(max(size, 64), 1024))
        key = (image_id, size)
        with self._thumb_lock:
            if key in self._thumbs:
                self._thumbs.move_to_end(key)
                return self._thumbs[key]
        p = ROOT / self.df.iloc[self.pos[image_id]]["local_path"]
        if not p.exists():
            return None
        with Image.open(p) as im:
            im = im.convert("RGB")
            im.thumbnail((size, size))
            buf = io.BytesIO()
            im.save(buf, "JPEG", quality=85)
        data = buf.getvalue()
        with self._thumb_lock:
            self._thumbs[key] = data
            while len(self._thumbs) > 3000:
                self._thumbs.popitem(last=False)
        return data

    # ---- ranking -----------------------------------------------------------------------------
    def _rank(self, qv: dict[str, np.ndarray], k: int, alpha: float, exclude: np.ndarray | None) -> dict:
        scores = {}
        if "dinov2" in qv:
            scores["dinov2"] = self.emb["dinov2"] @ qv["dinov2"]
        if "siglip2" in qv:
            scores["siglip2"] = self.emb["siglip2"] @ qv["siglip2"]
        if len(scores) == 2:
            scores["hybrid"] = alpha * scores["dinov2"] + (1 - alpha) * scores["siglip2"]
        out = {}
        for name, s in scores.items():
            s = s.copy()
            if exclude is not None:
                s[exclude] = -np.inf
            top = np.argpartition(-s, k)[:k]
            top = top[np.argsort(-s[top])]
            out[name] = [{**self.meta(int(i)), "score": float(s[i])} for i in top]
        return out

    def by_figure(self, image_id: str, k: int, alpha: float, same_paper: bool) -> dict:
        i = self.pos[image_id]
        excl = (self.paper == self.paper[i]) if not same_paper else np.zeros(len(self.paper), bool)
        excl[i] = True
        res = self._rank({n: self.emb[n][i] for n in ("dinov2", "siglip2")}, k, alpha, excl)
        return {"query": self.meta(i), "results": res}

    def random_flow(self, seed: int | None = None) -> str:
        rng = np.random.default_rng(seed)
        labelled = [i for i in self.labels if self.labels[i].get("vf") and i in self.pos]
        pool = labelled if labelled and rng.random() < 0.7 else [self.df.iloc[j]["image_id"] for j in self.flow_idx]
        return str(pool[int(rng.integers(len(pool)))])

    # ---- encoders (lazy, local cache only) ---------------------------------------------------
    def _load(self, name: str):
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        with self._model_lock:
            if name in self._models:
                return self._models[name]
            dev = "cuda" if torch.cuda.is_available() else "cpu"
            mid = self.model_ids[name]
            if name == "dinov2":
                dtype = torch.float16 if dev == "cuda" else torch.float32
                proc = AutoImageProcessor.from_pretrained(mid, local_files_only=True)
            else:
                dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if dev == "cuda" else torch.float32
                proc = AutoProcessor.from_pretrained(mid, local_files_only=True)
            model = AutoModel.from_pretrained(mid, dtype=dtype, local_files_only=True).to(dev).eval()
            self._models[name] = (proc, model, dev, dtype)
            return self._models[name]

    def _embed_image(self, img: Image.Image) -> dict[str, np.ndarray]:
        import torch
        import torch.nn.functional as F

        from src.similarity.extract_embeddings import to_tensor_features

        out = {}
        with torch.inference_mode():
            proc, model, dev, dtype = self._load("dinov2")
            x = {k: v.to(device=dev, dtype=dtype if v.is_floating_point() else None)
                 for k, v in proc(images=[img], return_tensors="pt").items()}
            out["dinov2"] = F.normalize(model(**x).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy()[0]
            proc, model, dev, dtype = self._load("siglip2")
            x = {k: v.to(device=dev, dtype=dtype if v.is_floating_point() else None)
                 for k, v in proc(images=[img], return_tensors="pt").items()}
            out["siglip2"] = F.normalize(to_tensor_features(model.get_image_features(**x)).float(), dim=-1).cpu().numpy()[0]
        return out

    def _embed_text(self, text: str) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        from src.similarity.extract_embeddings import to_tensor_features

        proc, model, dev, _ = self._load("siglip2")
        with torch.inference_mode():
            x = proc(text=[text.lower()], padding="max_length", max_length=64, truncation=True, return_tensors="pt").to(dev)
            return F.normalize(to_tensor_features(model.get_text_features(**x)).float(), dim=-1).cpu().numpy()[0]

    def _remember(self, token: str, qv: dict[str, np.ndarray]) -> None:
        self._queries[token] = qv
        while len(self._queries) > 20:
            self._queries.popitem(last=False)

    def by_upload(self, data: bytes, k: int, alpha: float) -> dict:
        img = Image.open(io.BytesIO(data)).convert("RGB")
        qv = self._embed_image(img)
        token = secrets.token_hex(8)
        self._remember(token, qv)
        return {"token": token, "results": self._rank(qv, k, alpha, None)}

    def by_text(self, text: str, k: int) -> dict:
        qv = {"siglip2": self._embed_text(text)}
        return {"results": self._rank(qv, k, 0.5, None)}

    def by_token(self, token: str, k: int, alpha: float) -> dict | None:
        qv = self._queries.get(token)
        return None if qv is None else {"token": token, "results": self._rank(qv, k, alpha, None)}


# --------------------------------------------------------------------------------------------------
# Failure-to-task table
# --------------------------------------------------------------------------------------------------
def failure_table() -> list[dict]:
    p = ROOT / "results/failure_task_impact.csv"
    return pd.read_csv(p).fillna("").to_dict("records") if p.exists() else []
