"""Steps 1.2 / 2.2: Generate VTK 3D vector-field ground-truth meshes (.glb/.ply), front input PNGs, and task JSONs.

For each case in vector_fields.SYNTHETIC_CASES:
  1. Builds the capped/closed VTK polydata with baked velocity RGBA vertex colors.
  2. Normalizes geometry to centered unit bounding sphere (radius = 1.0) so all GT meshes
     share a canonical coordinate frame before export.
  3. Exports gt.glb + gt.ply via Trimesh and IMMEDIATELY reloads gt.glb to verify
     vertex colors (velocity colormap) and closed/watertight quality survived export.
  4. Renders the crisp front (0-deg) 2D input PNG handed to the generators. Clutter variants get the
     same render plus a bounding-box outline, 3D axes with ticks, a speed colour bar and a panel
     label; their ground truth is their base case's.
  5. Writes cameras.json and tasks_gt.json.

A case whose gt.glb and input_front.png already exist is kept as it is (its inputs were already sent
to the generators); pass --overwrite to rebuild it.

Usage:
    uv run python -m src.benchmark.generate_gt
    uv run python -m src.benchmark.generate_gt --cases syn_lorenz_tangle --overwrite
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
import vtk
import yaml
from vtkmodules.util import numpy_support

from src.benchmark.vector_fields import INPUT_CLUTTER, SYNTHETIC_CASES, _make_speed_ctf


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
    clutter: dict | None = None,
    lighting: bool = True,
) -> dict:
    """Render clean front 2D figure on white background for Image-to-3D input.

    clutter = {"label": "(a)", "speed_range": [vmin, vmax]} adds paper-figure clutter around the
    unchanged object: box outline, 3D axes with ticks, colour bar, panel label.
    lighting=False draws every surface in its flat colormap colour (no shading or highlights), like a
    flat-coloured figure; the camera is unchanged, so occlusion and perspective stay."""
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
    if not lighting:
        prop.LightingOff()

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
    if clutter:
        _add_clutter(renderer, mesh, clutter, size)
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


def _clutter_bounds(mesh: trimesh.Trimesh) -> list[float]:
    lo, hi = mesh.bounds
    pad = 0.04 * (hi - lo).max()
    return [float(v) for pair in zip(lo - pad, hi + pad) for v in pair]  # xmin, xmax, ymin, ...


def fit_clutter_camera_distance(mesh: trimesh.Trimesh, u_max: float = 0.68, v_max: float = 0.80,
                                view_angle: float = 35.0) -> float:
    """Smallest front-camera distance (from 3.2 up) at which the padded box fits inside the frame, left
    of the colour bar (which starts at u = 0.76) and below the panel label, like a paper figure."""
    b = np.array(_clutter_bounds(mesh)).reshape(3, 2)
    corners = np.array([[x, y, z] for x in b[0] for y in b[1] for z in b[2]])
    t = np.tan(np.radians(view_angle / 2))
    d = 3.2
    while True:
        depth = d - corners[:, 2]
        if (np.abs(corners[:, 0] / (depth * t)).max() <= u_max
                and np.abs(corners[:, 1] / (depth * t)).max() <= v_max):
            return round(d, 2)
        d += 0.05


def _add_clutter(renderer: vtk.vtkRenderer, mesh: trimesh.Trimesh, clutter: dict, size: tuple[int, int]) -> None:
    black = (0.1, 0.1, 0.1)
    bounds = _clutter_bounds(mesh)

    outline = vtk.vtkOutlineSource()
    outline.SetBounds(*bounds)
    om = vtk.vtkPolyDataMapper()
    om.SetInputConnection(outline.GetOutputPort())
    oa = vtk.vtkActor()
    oa.SetMapper(om)
    oa.GetProperty().SetColor(*black)
    oa.GetProperty().SetLineWidth(1.5)
    oa.GetProperty().LightingOff()
    renderer.AddActor(oa)

    axes = vtk.vtkCubeAxesActor()
    axes.SetBounds(*bounds)
    axes.SetCamera(renderer.GetActiveCamera())
    axes.SetFlyModeToOuterEdges()
    axes.SetXTitle("x")
    axes.SetYTitle("y")
    axes.SetZTitle("z")
    axes.SetLabelScaling(False, 0, 0, 0)
    axes.ZAxisVisibilityOff()  # seen end-on from the front view, its ticks collapse into a black smudge
    for i in range(3):
        axes.GetTitleTextProperty(i).SetColor(*black)
        axes.GetLabelTextProperty(i).SetColor(*black)
    for prop in (axes.GetXAxesLinesProperty(), axes.GetYAxesLinesProperty(), axes.GetZAxesLinesProperty()):
        prop.SetColor(*black)
    renderer.AddActor(axes)

    vmin, vmax = clutter["speed_range"]
    bar = vtk.vtkScalarBarActor()
    bar.SetLookupTable(_make_speed_ctf(vmin, vmax))
    bar.SetTitle("speed")
    bar.SetNumberOfLabels(5)
    bar.SetLabelFormat("%.1f")
    bar.SetPosition(0.88, 0.2)
    bar.SetWidth(0.09)
    bar.SetHeight(0.6)
    for tp in (bar.GetTitleTextProperty(), bar.GetLabelTextProperty()):
        tp.SetColor(*black)
        tp.ShadowOff()
        tp.ItalicOff()
    renderer.AddViewProp(bar)

    label = vtk.vtkTextActor()
    label.SetInput(clutter["label"])
    label.GetTextProperty().SetFontSize(int(size[1] * 0.045))
    label.GetTextProperty().SetColor(*black)
    label.GetTextProperty().BoldOn()
    label.SetDisplayPosition(int(size[0] * 0.03), int(size[1] * 0.92))
    renderer.AddViewProp(label)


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
    ap = argparse.ArgumentParser(description="Build the synthetic ground-truth meshes and input renders.")
    ap.add_argument("--cases", nargs="+", choices=list(SYNTHETIC_CASES), help="default: all")
    ap.add_argument("--overwrite", action="store_true", help="rebuild cases whose files already exist")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path("configs/benchmark.yaml").read_text(encoding="utf-8"))
    gt_root = Path(cfg["paths"]["synthetic_gt_dir"])
    render_size = tuple(cfg["benchmark"]["render_size"])
    canonical_views = cfg["benchmark"]["canonical_views"]

    selected = args.cases or list(SYNTHETIC_CASES)
    for case_id in selected:
        spec = SYNTHETIC_CASES[case_id]
        case_dir = gt_root / case_id
        glb_path = case_dir / "gt.glb"
        ply_path = case_dir / "gt.ply"
        front_png = case_dir / "input_front.png"
        if glb_path.exists() and front_png.exists() and not args.overwrite:
            print(f"\n{case_id}: kept (files exist; --overwrite to rebuild)")
            continue
        case_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nBuilding {case_id} ...")

        poly, tasks_gt = spec["builder"]()
        mesh = vtk_polydata_to_trimesh(poly)
        mesh.export(glb_path)
        mesh.export(ply_path)

        glb_stats = verify_reloaded_glb(glb_path)

        # Render the canonical front_0 2D input image handed to the generators
        clutter, distance = None, 3.2
        if "clutter" in spec:
            # Pulled back so the whole box shows; the same view without clutter is the oracle-cleaned input
            clutter = {**spec["clutter"], "speed_range": tasks_gt["speed_range"]}
            distance = fit_clutter_camera_distance(mesh)
            noclutter_png = case_dir / "input_front_noclutter.png"
            render_front_input_png(mesh, noclutter_png, size=render_size, camera_distance=distance)
            tasks_gt = {**tasks_gt, "case_id": case_id, "base_case": spec["base"],
                        "title": tasks_gt["title"] + " (paper clutter)",
                        "input_clutter": f"{INPUT_CLUTTER} {spec['clutter']['label']}",
                        "input_front_noclutter_png": noclutter_png.as_posix(),
                        "expected_challenge": "Same ground truth as the base case; tests whether generators build the "
                                              "box outline, axes and colour bar into geometry (as on real_streamlines_vis2010)."}
        front_cam = render_front_input_png(mesh, front_png, size=render_size, azimuth=0.0, elevation=0.0,
                                           camera_distance=distance, clutter=clutter)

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

    # Summary over every case on disk, built or kept
    summary = []
    for case_id in SYNTHETIC_CASES:
        tj = gt_root / case_id / "tasks_gt.json"
        if tj.exists():
            summary.append({"case_id": case_id, **json.loads(tj.read_text(encoding="utf-8"))["glb_stats"]})
    (gt_root / "gt_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n{len(summary)} synthetic VTK ground-truth scenes in {gt_root}")


if __name__ == "__main__":
    main()
