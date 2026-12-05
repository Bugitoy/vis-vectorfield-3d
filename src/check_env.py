"""Step 1.0: Environment & hardware verification script.

Checks:
1. Python 3.12 runtime
2. PyTorch + CUDA GPU execution (RTX 5070 Ti)
3. VTK offscreen rendering (produces non-empty RGB frame)
4. Trimesh GLB export/import round-trip + 64^3 voxelization
5. Core Pass 1 library imports & configs/benchmark.yaml loading
"""

from __future__ import annotations

import io
import platform
import sys
from pathlib import Path

import yaml


def check_python() -> None:
    major, minor = sys.version_info[:2]
    print(f"[1/5] Python: {platform.python_version()} ({sys.executable})")
    if (major, minor) != (3, 12):
        raise RuntimeError(f"Expected Python 3.12.x inside .venv, got {major}.{minor}")


def check_pytorch_cuda() -> None:
    import torch

    print(f"[2/5] PyTorch: {torch.__version__} | CUDA runtime: {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available in PyTorch! Check the cu128/cu132 wheel index.")

    device_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    # Run a real GPU matmul to confirm Blackwell (sm_120) kernel execution works
    a = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    b = torch.randn(512, 512, device="cuda", dtype=torch.float16)
    c = (a @ b).float().mean().item()
    print(f"      GPU: {device_name} ({vram_gb:.1f} GB VRAM) | FP16 matmul check OK (mean={c:.4f})")


def check_vtk_offscreen() -> None:
    import numpy as np
    import vtk
    from vtkmodules.util import numpy_support

    src = vtk.vtkSphereSource()
    src.SetThetaResolution(24)
    src.SetPhiResolution(24)

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(src.GetOutputPort())

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.GetProperty().SetColor(0.2, 0.7, 0.9)

    renderer = vtk.vtkRenderer()
    renderer.AddActor(actor)
    renderer.SetBackground(0.05, 0.05, 0.08)

    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1)
    win.AddRenderer(renderer)
    win.SetSize(256, 256)
    renderer.ResetCamera()
    win.Render()

    w2if = vtk.vtkWindowToImageFilter()
    w2if.SetInput(win)
    w2if.Update()

    img = w2if.GetOutput()
    dims = img.GetDimensions()
    arr = numpy_support.vtk_to_numpy(img.GetPointData().GetScalars()).reshape(dims[1], dims[0], -1)
    if arr.size == 0 or float(arr.std()) < 1.0:
        raise RuntimeError("VTK offscreen render produced a blank or constant image.")

    print(
        f"[3/5] VTK: {vtk.vtkVersion.GetVTKVersion()} | Offscreen render OK "
        f"(shape={arr.shape}, std={arr.std():.1f})"
    )


def check_trimesh_glb_voxel() -> None:
    import trimesh

    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.5)
    glb_bytes = mesh.export(file_type="glb")
    reloaded = trimesh.load(io.BytesIO(glb_bytes), file_type="glb", force="mesh")
    if len(reloaded.vertices) == 0 or len(reloaded.faces) == 0:
        raise RuntimeError("GLB export/import round-trip returned empty mesh.")

    vox = reloaded.voxelized(pitch=1.0 / 32.0)
    filled = vox.fill()
    print(
        f"[4/5] Trimesh: {trimesh.__version__} | GLB round-trip OK "
        f"(verts={len(reloaded.vertices)}, watertight={reloaded.is_watertight}, "
        f"voxels_filled={int(filled.filled_count)})"
    )


def check_core_packages_and_config() -> None:
    import matplotlib
    import pandas
    import PIL
    import pyarrow
    import requests
    import scipy
    import timm
    import tqdm
    import transformers

    cfg_path = Path("configs/benchmark.yaml")
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing config file: {cfg_path}")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    models = cfg.get("similarity", {}).get("models", {})
    print(
        f"[5/5] Core libs OK: transformers={transformers.__version__}, timm={timm.__version__}, "
        f"scipy={scipy.__version__}, pandas={pandas.__version__}, pyarrow={pyarrow.__version__}, "
        f"matplotlib={matplotlib.__version__}, PIL={PIL.__version__}, tqdm={tqdm.__version__}, "
        f"requests={requests.__version__}"
    )
    print(f"      Config loaded: {cfg_path} | Similarity models: {list(models.keys())}")


def main() -> None:
    print("=== Step 1.0 Environment Check ===")
    check_python()
    check_pytorch_cuda()
    check_vtk_offscreen()
    check_trimesh_glb_voxel()
    check_core_packages_and_config()
    print("=== ALL CHECKS PASSED ===")


if __name__ == "__main__":
    main()
