"""Step 1.2: Generate VTK 3D vector-field ground-truth meshes (.glb/.ply), front input PNGs, and task JSONs.

For each pilot case in vector_fields.PILOT_CASES:
  1. Builds the capped/closed VTK polydata with baked velocity RGBA vertex colors.
  2. Normalizes geometry to centered unit bounding sphere (radius = 1.0) so all GT meshes
     share a canonical coordinate frame before export.
  3. Exports gt.glb + gt.ply via Trimesh and IMMEDIATELY reloads gt.glb to verify
     vertex colors (velocity colormap) and closed/watertight quality survived export.
  4. Renders the crisp front (0-deg) 2D input PNG handed to Tripo / Meshy / TRELLIS.2.
  5. Writes cameras.json and tasks_gt.json.

Usage:
    uv run python -m src.benchmark.generate_gt
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import trimesh
import vtk
import yaml
from vtkmodules.util import numpy_support

from src.benchmark.vector_fields import PILOT_CASES


def vtk_polydata_to_trimesh(poly: vtk.vtkPolyData) -> trimesh.Trimesh:
    """Convert a triangulated VTK polydata (with 'RGBA' point scalars) into a normalized Trimesh."""
    pts = numpy_support.vtk_to_numpy(poly.GetPoints().GetData()).astype(np.float64)

    # Extract triangle connectivity cleanly (VTK 9.6+ API, zero deprecation warnings)
    conn = numpy_support.vtk_to_numpy(poly.GetPolys().GetConnectivityArray())
    n_cells = poly.GetNumberOfPolys()
    faces = conn.reshape(n_cells, 3).astype(np.int64)

    rgba_arr = poly.GetPointData().GetArray("RGBA")
    if rgba_arr is None:
        raise RuntimeError("Missing 'RGBA' vertex color array on VTK polydata.")
    vertex_colors = numpy_support.vtk_to_numpy(rgba_arr).astype(np.uint8)

    # Normalize to centered unit bounding sphere (centroid=0, max_radius=1.0)
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    pts = pts - center
    max_r = float(np.linalg.norm(pts, axis=1).max())
    if max_r > 0:
        pts = pts / max_r

    mesh = trimesh.Trimesh(vertices=pts, faces=faces, vertex_colors=vertex_colors, process=False)
    return mesh


def trimesh_to_vtk_polydata(mesh: trimesh.Trimesh) -> vtk.vtkPolyData:
    """Convert a normalized vertex-colored Trimesh back into vtkPolyData for crisp input rendering."""
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(mesh.vertices.astype(np.float32), deep=True))

    n_faces = len(mesh.faces)
    offsets = np.arange(0, (n_faces + 1) * 3, 3, dtype=np.int64)
    conn = mesh.faces.astype(np.int64).ravel()
    cells = vtk.vtkCellArray()
    cells.SetData(
        numpy_support.numpy_to_vtkIdTypeArray(offsets, deep=True),
        numpy_support.numpy_to_vtkIdTypeArray(conn, deep=True),
    )

    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)

    colors = np.asarray(mesh.visual.vertex_colors, dtype=np.uint8)
    vtk_rgba = numpy_support.numpy_to_vtk(colors, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_rgba.SetName("RGBA")
    poly.GetPointData().SetScalars(vtk_rgba)
    return poly


def render_front_input_png(
    mesh: trimesh.Trimesh,
    out_png: Path,
    size: tuple[int, int] = (768, 768),
    azimuth: float = 0.0,
    elevation: float = 0.0,
    camera_distance: float = 3.2,
) -> dict:
    """Render clean front 2D figure on white background for Image-to-3D input."""
    poly = trimesh_to_vtk_polydata(mesh)

    normals = vtk.vtkPolyDataNormals()
    normals.SetInputData(poly)
    normals.ComputePointNormalsOn()
    normals.SplittingOff()
    normals.Update()

    mapper = vtk.vtkPolyDataMapper()
    mapper.SetInputConnection(normals.GetOutputPort())
    mapper.SetColorModeToDirectScalars()
    mapper.ScalarVisibilityOn()

    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    prop = actor.GetProperty()
    prop.SetInterpolationToPhong()
    prop.SetAmbient(0.28)
    prop.SetDiffuse(0.75)
    prop.SetSpecular(0.25)
    prop.SetSpecularPower(22)

    renderer = vtk.vtkRenderer()
    renderer.AddActor(actor)
    renderer.SetBackground(1.0, 1.0, 1.0)  # Clean white studio background for Image-to-3D

    # Two balanced studio lights so depth shading is crisp without harsh black shadows
    key_light = vtk.vtkLight()
    key_light.SetPosition(2.5, 3.0, 4.0)
    key_light.SetFocalPoint(0.0, 0.0, 0.0)
    key_light.SetIntensity(0.85)
    renderer.AddLight(key_light)

    fill_light = vtk.vtkLight()
    fill_light.SetPosition(-3.0, -1.5, 2.5)
    fill_light.SetFocalPoint(0.0, 0.0, 0.0)
    fill_light.SetIntensity(0.45)
    renderer.AddLight(fill_light)

    cam = renderer.GetActiveCamera()
    cam.SetFocalPoint(0.0, 0.0, 0.0)
    cam.SetPosition(0.0, 0.0, camera_distance)
    cam.SetViewUp(0.0, 1.0, 0.0)
    cam.SetViewAngle(35.0)
    cam.Azimuth(azimuth)
    cam.Elevation(elevation)
    cam.OrthogonalizeViewUp()
    renderer.ResetCameraClippingRange()

    win = vtk.vtkRenderWindow()
    win.SetOffScreenRendering(1)
    win.SetMultiSamples(4)
    win.AddRenderer(renderer)
    win.SetSize(size[0], size[1])
    win.Render()

    w2if = vtk.vtkWindowToImageFilter()
    w2if.SetInput(win)
    w2if.Update()

    out_png.parent.mkdir(parents=True, exist_ok=True)
    writer = vtk.vtkPNGWriter()
    writer.SetFileName(str(out_png))
    writer.SetInputConnection(w2if.GetOutputPort())
    writer.Write()

    return {
        "position": list(cam.GetPosition()),
        "focal_point": list(cam.GetFocalPoint()),
        "view_up": list(cam.GetViewUp()),
        "view_angle": float(cam.GetViewAngle()),
        "camera_distance": camera_distance,
        "render_size": list(size),
    }


def verify_reloaded_glb(glb_path: Path) -> dict:
    """Reload exported gt.glb to confirm vertex colors (colormap) and geometry survived export."""
    reloaded = trimesh.load(glb_path, force="mesh")
    if not isinstance(reloaded, trimesh.Trimesh) or len(reloaded.vertices) == 0:
        raise RuntimeError(f"Reloaded GLB is empty or not a mesh: {glb_path}")

    has_colors = False
    rgb_std = 0.0
    if hasattr(reloaded.visual, "vertex_colors") and reloaded.visual.vertex_colors is not None:
        vc = np.asarray(reloaded.visual.vertex_colors)
        if vc.ndim == 2 and vc.shape[0] == len(reloaded.vertices) and vc.shape[1] >= 3:
            rgb_std = float(vc[:, :3].astype(np.float32).std())
            has_colors = rgb_std > 10.0

    if not has_colors:
        raise RuntimeError(
            f"GLB color verification FAILED for {glb_path}: vertex colors missing or flat gray (rgb_std={rgb_std:.2f})"
        )

    # Check watertightness after welding duplicate vertices cleanly
    welded = reloaded.copy()
    welded.merge_vertices()
    return {
        "vertices": int(len(reloaded.vertices)),
        "faces": int(len(reloaded.faces)),
        "is_watertight_raw": bool(reloaded.is_watertight),
        "is_watertight_welded": bool(welded.is_watertight),
        "vertex_color_rgb_std": round(rgb_std, 2),
        "bounds_min": [round(float(x), 4) for x in reloaded.bounds[0]],
        "bounds_max": [round(float(x), 4) for x in reloaded.bounds[1]],
        "file_size_kb": round(glb_path.stat().st_size / 1024.0, 1),
    }


def main() -> None:
    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text(encoding="utf-8"))
    gt_root = Path(cfg["paths"]["synthetic_gt_dir"])
    render_size = tuple(cfg["benchmark"]["render_size"])
    canonical_views = cfg["benchmark"]["canonical_views"]

    summary: list[dict] = []
    for case_id, builder_fn in PILOT_CASES.items():
        case_dir = gt_root / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nBuilding {case_id} ...")

        poly, tasks_gt = builder_fn()
        mesh = vtk_polydata_to_trimesh(poly)

        glb_path = case_dir / "gt.glb"
        ply_path = case_dir / "gt.ply"
        mesh.export(glb_path)
        mesh.export(ply_path)

        glb_stats = verify_reloaded_glb(glb_path)

        # Render the canonical front_0 2D input image handed to Tripo / Meshy / TRELLIS.2
        front_png = case_dir / "input_front.png"
        front_cam = render_front_input_png(mesh, front_png, size=render_size, azimuth=0.0, elevation=0.0)

        cameras_meta = {
            "case_id": case_id,
            "front_input_camera": front_cam,
            "canonical_views": canonical_views,
            "camera_distance": 3.2,
            "view_angle": 35.0,
            "render_size": list(render_size),
        }
        (case_dir / "cameras.json").write_text(json.dumps(cameras_meta, indent=2), encoding="utf-8")

        tasks_gt["glb_stats"] = glb_stats
        tasks_gt["input_front_png"] = str(front_png.as_posix())
        tasks_gt["gt_glb"] = str(glb_path.as_posix())
        (case_dir / "tasks_gt.json").write_text(json.dumps(tasks_gt, indent=2), encoding="utf-8")

        print(
            f"  OK -> {glb_path.name} ({glb_stats['file_size_kb']} KB, "
            f"faces={glb_stats['faces']:,}, watertight={glb_stats['is_watertight_welded']}, "
            f"rgb_std={glb_stats['vertex_color_rgb_std']})"
        )
        summary.append({"case_id": case_id, **glb_stats})

    (gt_root / "gt_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nGenerated {len(summary)} synthetic VTK ground-truth scenes -> {gt_root}")


if __name__ == "__main__":
    main()
