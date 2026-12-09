"""Steps 1.2 / 2.2: Analytical 3D vector fields and VTK mesh builders for the synthetic benchmark.

Each builder returns:
  - polydata: vtkPolyData (triangulated, closed/capped, with an 'RGBA' uint8 vertex color array)
  - tasks_gt: dict of ground-truth answers aligned with Forsberg, Chen & Laidlaw (IEEE TVCG 2009)
              plus our separate 3D spatial depth / occlusion check.

Pass 1 pilot cases (3 contrasting topologies):
  1. syn_swirl_vortex       : Thin helical streamtubes with open interior gaps (CappingOn)
  2. syn_curved_stent_flow  : Helical streamtubes inside an open curved stent ring frame
  3. syn_arrow_glyphs       : Disconnected 3D velocity arrow glyphs on a 3D source-sink dipole

Pass 2 additions (Step 2.2). Three pairs draw one field with two encodings, so encoding is the only
difference within a pair:
  4. syn_dipole_streamtubes : the arrow-glyph dipole as streamtubes (pair with 3)
  5. syn_vortex_ribbons     : the swirl vortex as twisting stream ribbons (pair with 1)
  6. syn_stream_surface     : a Burgers-type vortex as one spiral stream surface
  7. syn_vortex_cone_glyphs : the same Burgers-type vortex as 343 dense cone glyphs (pair with 6)
  8. syn_saddle_node_lines  : a saddle and a sink node joined by thin streamlines
  9. syn_spiral_saddle      : a spiral saddle (focus-saddle) critical point as streamtubes
 10. syn_lorenz_tangle      : three Lorenz-attractor trajectories as thin tangled lines
Clutter variants share their base case's ground truth; only the input image gains a bounding box,
3D axes with ticks, a colour bar and a panel label (see SYNTHETIC_CASES):
 11. syn_swirl_vortex_clutter, 12. syn_saddle_node_lines_clutter

Encoding x shading set (CUE_GRID): the dipole, the swirl vortex and the Burgers vortex, each as thin
lines, tubes and glyphs. Five scenes fill the grid's gaps:
 13. syn_dipole_lines        : the dipole streamtubes' curves as thin lines
 14. syn_swirl_vortex_lines  : the swirl vortex tubes' curves as thin lines
 15. syn_swirl_vortex_arrows : the swirl vortex as 80 arrow glyphs (like the dipole's)
 16. syn_burgers_lines       : 14 Burgers vortex streamlines as thin lines
 17. syn_burgers_tubes       : the same 14 streamlines as tubes
"""

from __future__ import annotations

import numpy as np
import vtk
from vtkmodules.util import numpy_support


def _make_image_vector_field(
    grid_n: int,
    bounds: tuple[float, float, float, float, float, float],
    vec_fn,
) -> vtk.vtkImageData:
    """Sample an analytical vector function f(x, y, z) -> (vx, vy, vz) onto a vtkImageData grid."""
    xmin, xmax, ymin, ymax, zmin, zmax = bounds
    xs = np.linspace(xmin, xmax, grid_n, dtype=np.float32)
    ys = np.linspace(ymin, ymax, grid_n, dtype=np.float32)
    zs = np.linspace(zmin, zmax, grid_n, dtype=np.float32)
    # VTK vtkImageData uses Fortran (x fastest, then y, then z) ordering
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    vx, vy, vz = vec_fn(gx, gy, gz)

    vecs = np.stack([vx, vy, vz], axis=-1).reshape(-1, 3, order="F").astype(np.float32)
    speed = np.linalg.norm(vecs, axis=1).astype(np.float32)

    img = vtk.vtkImageData()
    img.SetDimensions(grid_n, grid_n, grid_n)
    img.SetOrigin(xmin, ymin, zmin)
    img.SetSpacing(
        (xmax - xmin) / (grid_n - 1),
        (ymax - ymin) / (grid_n - 1),
        (zmax - zmin) / (grid_n - 1),
    )

    vtk_vecs = numpy_support.numpy_to_vtk(vecs, deep=True, array_type=vtk.VTK_FLOAT)
    vtk_vecs.SetName("Velocity")
    img.GetPointData().SetVectors(vtk_vecs)

    vtk_spd = numpy_support.numpy_to_vtk(speed, deep=True, array_type=vtk.VTK_FLOAT)
    vtk_spd.SetName("Speed")
    img.GetPointData().SetScalars(vtk_spd)
    return img


def _make_speed_ctf(vmin: float, vmax: float) -> vtk.vtkColorTransferFunction:
    """Perceptually rich blue -> cyan -> yellow -> red speed colormap (matches SciVis papers)."""
    ctf = vtk.vtkColorTransferFunction()
    ctf.SetColorSpaceToRGB()
    t = lambda frac: vmin + frac * (vmax - vmin)
    ctf.AddRGBPoint(t(0.00), 0.12, 0.24, 0.72)  # deep blue (slow)
    ctf.AddRGBPoint(t(0.30), 0.10, 0.70, 0.85)  # cyan
    ctf.AddRGBPoint(t(0.60), 0.96, 0.82, 0.16)  # bright yellow
    ctf.AddRGBPoint(t(0.85), 0.93, 0.36, 0.12)  # orange-red
    ctf.AddRGBPoint(t(1.00), 0.72, 0.05, 0.12)  # crimson (fast)
    return ctf


def _bake_scalar_rgba(poly: vtk.vtkPolyData, scalar_name: str, vmin: float, vmax: float) -> vtk.vtkPolyData:
    """Map a point scalar array through our speed colormap into an explicit uint8 RGBA array."""
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()
    out = tri.GetOutput()

    arr = out.GetPointData().GetArray(scalar_name)
    if arr is None:
        raise RuntimeError(f"Expected point scalar array '{scalar_name}' on polydata.")
    vals = numpy_support.vtk_to_numpy(arr).astype(np.float64)

    ctf = _make_speed_ctf(vmin, vmax)
    rgba = np.empty((len(vals), 4), dtype=np.uint8)
    for i, v in enumerate(vals):
        r, g, b = ctf.GetColor(float(np.clip(v, vmin, vmax)))
        rgba[i, 0] = int(round(r * 255))
        rgba[i, 1] = int(round(g * 255))
        rgba[i, 2] = int(round(b * 255))
        rgba[i, 3] = 255

    vtk_rgba = numpy_support.numpy_to_vtk(rgba, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_rgba.SetName("RGBA")
    out.GetPointData().SetScalars(vtk_rgba)
    return out


def _bake_constant_rgba(poly: vtk.vtkPolyData, rgb: tuple[int, int, int]) -> vtk.vtkPolyData:
    tri = vtk.vtkTriangleFilter()
    tri.SetInputData(poly)
    tri.PassLinesOff()
    tri.PassVertsOff()
    tri.Update()
    out = tri.GetOutput()

    n_pts = out.GetNumberOfPoints()
    rgba = np.empty((n_pts, 4), dtype=np.uint8)
    rgba[:, 0] = rgb[0]
    rgba[:, 1] = rgb[1]
    rgba[:, 2] = rgb[2]
    rgba[:, 3] = 255
    vtk_rgba = numpy_support.numpy_to_vtk(rgba, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_rgba.SetName("RGBA")
    out.GetPointData().SetScalars(vtk_rgba)
    return out


def _polyline_to_capped_tube(
    points_xyz: np.ndarray,
    speeds: np.ndarray,
    radius: float,
    sides: int = 16,
) -> vtk.vtkPolyData:
    """Build a single capped streamtube from an ordered polyline with point speeds."""
    pts = vtk.vtkPoints()
    for p in points_xyz:
        pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))

    line = vtk.vtkPolyLine()
    line.GetPointIds().SetNumberOfIds(len(points_xyz))
    for i in range(len(points_xyz)):
        line.GetPointIds().SetId(i, i)

    cells = vtk.vtkCellArray()
    cells.InsertNextCell(line)

    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetLines(cells)

    vtk_spd = numpy_support.numpy_to_vtk(speeds.astype(np.float32), deep=True, array_type=vtk.VTK_FLOAT)
    vtk_spd.SetName("Speed")
    poly.GetPointData().SetScalars(vtk_spd)

    tube = vtk.vtkTubeFilter()
    tube.SetInputData(poly)
    tube.SetRadius(radius)
    tube.SetNumberOfSides(sides)
    tube.CappingOn()  # Closed/watertight ground-truth tubes!
    tube.Update()
    return tube.GetOutput()


def _closed_ring_torus(
    center: np.ndarray,
    normal: np.ndarray,
    binormal: np.ndarray,
    major_r: float,
    minor_r: float,
    n_major: int = 36,
    n_minor: int = 12,
) -> vtk.vtkPolyData:
    """Build a strictly closed, watertight 3D torus ring in the given (normal, binormal) plane."""
    u = np.linspace(0.0, 2.0 * np.pi, n_major, endpoint=False)
    v = np.linspace(0.0, 2.0 * np.pi, n_minor, endpoint=False)
    axis = np.cross(normal, binormal)
    axis /= np.linalg.norm(axis)

    pts = vtk.vtkPoints()
    for ui in u:
        rad_dir = np.cos(ui) * normal + np.sin(ui) * binormal
        ring_pt = center + major_r * rad_dir
        for vj in v:
            p = ring_pt + minor_r * (np.cos(vj) * rad_dir + np.sin(vj) * axis)
            pts.InsertNextPoint(float(p[0]), float(p[1]), float(p[2]))

    cells = vtk.vtkCellArray()
    for i in range(n_major):
        ni = (i + 1) % n_major
        for j in range(n_minor):
            nj = (j + 1) % n_minor
            p00 = i * n_minor + j
            p10 = ni * n_minor + j
            p11 = ni * n_minor + nj
            p01 = i * n_minor + nj
            cells.InsertNextCell(3, [p00, p10, p11])
            cells.InsertNextCell(3, [p00, p11, p01])

    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    return poly
def _append_polydatas(polys: list[vtk.vtkPolyData]) -> vtk.vtkPolyData:
    appender = vtk.vtkAppendPolyData()
    for p in polys:
        appender.AddInputData(p)
    appender.Update()
    cleaner = vtk.vtkCleanPolyData()
    cleaner.SetInputConnection(appender.GetOutputPort())
    cleaner.SetTolerance(1e-6)
    cleaner.Update()
    return cleaner.GetOutput()


# ---------------------------------------------------------------------------
# Case 1: Swirling 3D Streamtube Vortex (Capped VTK StreamTracer + TubeFilter)
# ---------------------------------------------------------------------------
def swirl_vortex_field(x, y, z):
    """Bent upward vortex (also drawn as ribbons in syn_vortex_ribbons). Works on arrays or scalars."""
    # Gently bent vortex core spine along Y
    cx = 0.18 * np.sin(1.6 * y)
    cz = 0.14 * np.cos(1.3 * y)
    dx = x - cx
    dz = z - cz
    r = np.sqrt(dx**2 + dz**2) + 1e-4

    # Tangential swirl peaks near core, slower further out
    swirl = 1.65 / (0.35 + r)
    # Mild inward pull near bottom, outward flare near top (funnel shape)
    radial = 0.25 * (y + 0.15)
    vx = -swirl * (dz / r) + radial * (dx / r)
    vz = swirl * (dx / r) + radial * (dz / r)
    vy = 0.72 + 0.35 * np.exp(-1.5 * r**2)
    return vx, vy, vz


def build_swirl_vortex() -> tuple[vtk.vtkPolyData, dict]:
    """Helical upward tornado/vortex with open interior spacing and radial speed gradient."""
    colored, vmin, vmax = _swirl_vortex_tubes(tube_radius=0.032, sides=18)

    tasks_gt = {
        "case_id": "syn_swirl_vortex",
        "title": "3D Swirling Streamtube Vortex",
        "encoding": "streamtubes",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "No isolated 3D stagnation point; continuous curved vortex core axis along Y.",
            "critical_point_classification": "N/A (helical vortex core line, non-zero axial upward velocity).",
            "advection_tracking": "14 distinct streamtubes spiral counter-clockwise upward from y=-0.95 to y=+1.1 without crossing or fusing.",
            "swirling_detection": "Strong counter-clockwise swirling/vorticity around the curved central axis.",
            "speed_comparison": "Inner core streamtubes are significantly faster (warm orange/red) than outer flared streamtubes (cool blue/cyan).",
        },
        "depth_occlusion_check": "Inner fast red/yellow spiral wraps inside outer blue/cyan helix with clear 3D gaps visible when rotated.",
        "expected_challenge": "Single-image 3D generators often fuse separated helical tubes into a solid funnel/cone blob.",
        "speed_range": [vmin, vmax],
    }
    return colored, tasks_gt


def _swirl_vortex_tubes(tube_radius: float, sides: int) -> tuple[vtk.vtkPolyData, float, float]:
    """The 14 swirl-vortex streamlines as capped speed-coloured tubes (thin lines at radius 0.008)."""
    field = _make_image_vector_field(48, (-1.2, 1.2, -1.1, 1.1, -1.2, 1.2), swirl_vortex_field)

    # Seed two concentric rings near bottom so streamlines stay well-separated with open gaps
    seed_pts = vtk.vtkPoints()
    for radius, n_seeds, y0 in [(0.24, 6, -0.95), (0.56, 8, -0.95)]:
        for k in range(n_seeds):
            ang = 2.0 * np.pi * k / n_seeds + (0.25 if radius > 0.4 else 0.0)
            seed_pts.InsertNextPoint(radius * np.cos(ang), y0, radius * np.sin(ang))

    seeds = vtk.vtkPolyData()
    seeds.SetPoints(seed_pts)

    tracer = vtk.vtkStreamTracer()
    tracer.SetInputData(field)
    tracer.SetSourceData(seeds)
    tracer.SetMaximumPropagation(4.2)
    tracer.SetInitialIntegrationStep(0.03)
    tracer.SetIntegrationDirectionToForward()
    tracer.SetIntegratorTypeToRungeKutta45()
    tracer.Update()

    tube = vtk.vtkTubeFilter()
    tube.SetInputConnection(tracer.GetOutputPort())
    tube.SetRadius(tube_radius)
    tube.SetNumberOfSides(sides)
    tube.CappingOn()  # Watertight capped streamtubes
    tube.Update()

    raw_poly = tube.GetOutput()
    spd = numpy_support.vtk_to_numpy(raw_poly.GetPointData().GetArray("Speed"))
    vmin, vmax = float(np.percentile(spd, 5)), float(np.percentile(spd, 95))
    return _bake_scalar_rgba(raw_poly, "Speed", vmin, vmax), vmin, vmax


# ---------------------------------------------------------------------------
# Case 2: Curved Vessel / Open Stent Internal Flow (Echoing stents-2022)
# ---------------------------------------------------------------------------
def build_curved_stent_flow() -> tuple[vtk.vtkPolyData, dict]:
    """Helical streamlines flowing through a curved S-bend artery framed by open stent rings."""
    s_vals = np.linspace(-1.0, 1.0, 140)

    def centerline(s: np.ndarray) -> np.ndarray:
        x = 1.05 * s
        y = 0.34 * np.sin(np.pi * s)
        z = 0.22 * np.cos(0.9 * np.pi * s) - 0.05
        return np.stack([x, y, z], axis=-1)

    pts_c = centerline(s_vals)
    # Compute smooth Frenet-like orthonormal frame along the curved vessel centerline
    tangents = np.gradient(pts_c, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    ref = np.array([0.0, 0.0, 1.0])
    normals = np.cross(tangents, ref)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    binormals = np.cross(tangents, normals)

    # 1. Internal helical flow streamtubes (8 distinct capped tubes)
    flow_tubes: list[vtk.vtkPolyData] = []
    # Inner fast core (3 tubes) + outer slower helical wall layer (5 tubes)
    configs = [
        (0.06, 0.0, 2.2, 0.92),
        (0.06, 2.1, 2.2, 0.90),
        (0.06, 4.2, 2.2, 0.88),
        (0.17, 0.0, 3.8, 0.35),
        (0.17, 1.25, 3.8, 0.42),
        (0.17, 2.51, 3.8, 0.38),
        (0.17, 3.77, 3.8, 0.45),
        (0.17, 5.03, 3.8, 0.32),
    ]
    for r_off, phase0, turns, base_spd in configs:
        # Mild constriction near s=0 accelerates flow (Venturi effect, realistic for stents!)
        constriction = 1.0 - 0.28 * np.exp(-8.0 * s_vals**2)
        r_local = r_off * constriction
        theta = phase0 + turns * (s_vals + 1.0) * 0.5 * np.pi
        curve = (
            pts_c
            + (r_local * np.cos(theta))[:, None] * normals
            + (r_local * np.sin(theta))[:, None] * binormals
        )
        # Speed spikes through the stenosis constriction near s=0
        spd = base_spd * (1.0 + 0.65 * np.exp(-7.0 * s_vals**2))
        flow_tubes.append(_polyline_to_capped_tube(curve, spd, radius=0.022, sides=14))

    flow_merged = _append_polydatas(flow_tubes)
    spd_arr = numpy_support.vtk_to_numpy(flow_merged.GetPointData().GetArray("Speed"))
    flow_colored = _bake_scalar_rgba(flow_merged, "Speed", float(spd_arr.min()), float(spd_arr.max()))

    # 2. Open stent ring struts encircling the curved flow (9 closed watertight torus rings + 3 struts)
    ring_polys: list[vtk.vtkPolyData] = []
    ring_indices = np.linspace(12, len(s_vals) - 13, 9, dtype=int)
    for idx in ring_indices:
        s_i = s_vals[idx]
        r_vessel = 0.27 * (1.0 - 0.16 * np.exp(-8.0 * s_i**2))
        ring_polys.append(
            _closed_ring_torus(
                center=pts_c[idx],
                normal=normals[idx],
                binormal=binormals[idx],
                major_r=r_vessel,
                minor_r=0.015,
                n_major=36,
                n_minor=12,
            )
        )

    # Add 3 sleek longitudinal stent connector bars along the exterior
    for phi_bar in (0.0, 2.0 * np.pi / 3.0, 4.0 * np.pi / 3.0):
        s_bar = s_vals[12 : len(s_vals) - 12]
        r_bar = 0.27 * (1.0 - 0.16 * np.exp(-8.0 * s_bar**2))
        bar_pts = (
            pts_c[12 : len(s_vals) - 12]
            + (r_bar * np.cos(phi_bar))[:, None] * normals[12 : len(s_vals) - 12]
            + (r_bar * np.sin(phi_bar))[:, None] * binormals[12 : len(s_vals) - 12]
        )
        ring_polys.append(_polyline_to_capped_tube(bar_pts, np.ones(len(bar_pts)), radius=0.012, sides=10))

    stent_merged = _append_polydatas(ring_polys)
    stent_colored = _bake_constant_rgba(stent_merged, (185, 194, 206))  # metallic cool silver-gray

    combined = _append_polydatas([flow_colored, stent_colored])

    tasks_gt = {
        "case_id": "syn_curved_stent_flow",
        "title": "Curved Stent Vessel Internal Helical Flow",
        "encoding": "streamtubes+stent_context",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "No stagnation critical points inside lumen; smooth continuous axial flow from left (-X) to right (+X).",
            "critical_point_classification": "N/A (laminar-helical internal vessel flow).",
            "advection_tracking": "8 distinct streamtubes enter at left inlet, twist helically through the narrowed central stent section, and exit at right.",
            "swirling_detection": "Moderate helical swirling present throughout the outer boundary layer.",
            "speed_comparison": "Fastest flow (red/orange) occurs in the central core and peaks at the narrowed mid-vessel constriction (x~0); outer helical tubes are slower (blue/cyan).",
        },
        "depth_occlusion_check": "Internal colored streamtubes clearly sit INSIDE the open metallic stent rings with hollow lumen gaps visible from all rotated angles.",
        "expected_challenge": "Single-image 3D models commonly over-fill the hollow stent cavity into a solid opaque sausage, hiding internal streamlines.",
        "speed_range": [float(spd_arr.min()), float(spd_arr.max())],
    }
    return combined, tasks_gt


# ---------------------------------------------------------------------------
# Case 3: 3D Dipole Vector-Field Arrow Glyphs (Disconnected Discrete 3D Arrows)
# ---------------------------------------------------------------------------
DIPOLE_SOURCE = np.array([-0.52, 0.0, 0.0], dtype=np.float64)
DIPOLE_SINK = np.array([+0.52, 0.0, 0.0], dtype=np.float64)


def dipole_field(pt: np.ndarray) -> np.ndarray:
    """Softened source-sink dipole (also drawn as streamtubes in syn_dipole_streamtubes)."""
    r1 = pt - DIPOLE_SOURCE
    r2 = pt - DIPOLE_SINK
    d1 = np.linalg.norm(r1)
    d2 = np.linalg.norm(r2)
    return r1 / (d1**3 + 0.08) - r2 / (d2**3 + 0.08)


def build_arrow_glyphs() -> tuple[vtk.vtkPolyData, dict]:
    """3D source-sink dipole rendered as discrete oriented, speed-colored 3D arrow glyphs."""
    p_src, p_snk, dipole_vec = DIPOLE_SOURCE, DIPOLE_SINK, dipole_field

    # Sample a clean 3D grid (5 x 4 x 4 = 80 points), skipping points sitting right on top of poles
    xs = np.linspace(-0.85, 0.85, 5)
    ys = np.linspace(-0.62, 0.62, 4)
    zs = np.linspace(-0.62, 0.62, 4)

    pts = vtk.vtkPoints()
    vecs = vtk.vtkFloatArray()
    vecs.SetNumberOfComponents(3)
    vecs.SetName("Velocity")
    spds = vtk.vtkFloatArray()
    spds.SetName("Speed")

    raw_speeds = []
    for x in xs:
        for y in ys:
            for z in zs:
                p = np.array([x, y, z], dtype=np.float64)
                if np.linalg.norm(p - p_src) < 0.18 or np.linalg.norm(p - p_snk) < 0.18:
                    continue
                v = dipole_vec(p)
                s = float(np.linalg.norm(v))
                # Normalize direction for glyph orientation, keep true speed for coloring & mild scaling
                pts.InsertNextPoint(x, y, z)
                vecs.InsertNextTuple3(float(v[0]), float(v[1]), float(v[2]))
                spds.InsertNextValue(s)
                raw_speeds.append(s)

    cloud = vtk.vtkPolyData()
    cloud.SetPoints(pts)
    cloud.GetPointData().SetVectors(vecs)
    cloud.GetPointData().SetScalars(spds)

    # Smooth capped 3D arrow primitive
    arrow = vtk.vtkArrowSource()
    arrow.SetTipResolution(18)
    arrow.SetShaftResolution(14)
    arrow.SetTipLength(0.38)
    arrow.SetTipRadius(0.14)
    arrow.SetShaftRadius(0.055)
    arrow.Update()

    # Use constant uniform glyph size (or log-compressed) so arrows stay crisp and never collide
    glyph = vtk.vtkGlyph3D()
    glyph.SetSourceConnection(arrow.GetOutputPort())
    glyph.SetInputData(cloud)
    glyph.SetVectorModeToUseVector()
    glyph.OrientOn()
    glyph.SetScaleModeToDataScalingOff()
    glyph.SetScaleFactor(0.28)
    glyph.Update()

    raw_glyphs = glyph.GetOutput()
    spd_arr = numpy_support.vtk_to_numpy(raw_glyphs.GetPointData().GetArray("Speed"))
    vmin, vmax = float(np.percentile(spd_arr, 5)), float(np.percentile(spd_arr, 95))
    glyphs_colored = _bake_scalar_rgba(raw_glyphs, "Speed", vmin, vmax)

    # Add two subtle landmark spheres marking the Source (warm gold) and Sink (deep navy) poles
    poles: list[vtk.vtkPolyData] = [glyphs_colored]
    for center, color in [(p_src, (230, 80, 30)), (p_snk, (35, 95, 210))]:
        sph = vtk.vtkSphereSource()
        sph.SetCenter(float(center[0]), float(center[1]), float(center[2]))
        sph.SetRadius(0.09)
        sph.SetThetaResolution(24)
        sph.SetPhiResolution(24)
        sph.Update()
        poles.append(_bake_constant_rgba(sph.GetOutput(), color))

    combined = _append_polydatas(poles)

    # Rotate the dipole slightly in 3D (22 deg around Y, 14 deg around X) so front_0 clearly shows 3D depth separation
    tf = vtk.vtkTransform()
    tf.RotateX(14.0)
    tf.RotateY(22.0)
    tpf = vtk.vtkTransformPolyDataFilter()
    tpf.SetTransform(tf)
    tpf.SetInputData(combined)
    tpf.Update()
    combined = tpf.GetOutput()

    tasks_gt = {
        "case_id": "syn_arrow_glyphs",
        "title": "3D Dipole Vector-Field Arrow Glyphs",
        "encoding": "arrow_glyphs",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "Two explicit critical points: one on the left (-0.52, 0, 0) and one on the right (+0.52, 0, 0).",
            "critical_point_classification": "Left pole (orange sphere) is a 3D source (arrows radiate outward); right pole (blue sphere) is a 3D sink (arrows converge inward).",
            "advection_tracking": "Arrows arc smoothly outward from the left source through 3D space and curve back into the right sink.",
            "swirling_detection": "No swirling/vorticity present (irrotational potential dipole field).",
            "speed_comparison": "Highest velocity (red/orange arrows) occurs immediately adjacent to the source/sink poles and along the central axis between them; outer corners are slowest (blue).",
        },
        "depth_occlusion_check": "80 disconnected 3D arrows occupy 4 distinct depth planes in Z with open space between every glyph.",
        "expected_challenge": "Single-image 3D models struggle severely with disconnected floating glyphs—often merging arrows into a blob, flattening them onto a 2.5D card, or erasing directional arrowheads.",
        "speed_range": [vmin, vmax],
    }
    return combined, tasks_gt



# ---------------------------------------------------------------------------
# Pass 2 helpers: RK4 tracing, polydata from arrays, thick sheets, markers, rotation
# ---------------------------------------------------------------------------
CP_MARKER_RGB = (60, 60, 60)  # neutral dark grey, outside the speed colormap


def _trace(vec, seed, step: float, n_max: int, stop, arc_length: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """RK4 integral curve of vec(p) -> (3,) from seed.

    arc_length=True traces at unit speed (even point spacing, good for tubes); False integrates in
    time (needed for stream surfaces, so neighbouring curves stay in step). stop(p) ends the curve.
    Returns the points and the true speed |v| at each point.
    """
    def f(q):
        v = np.asarray(vec(q), dtype=np.float64)
        if not arc_length:
            return v
        n = np.linalg.norm(v)
        return v / n if n > 1e-9 else np.zeros(3)

    p = np.asarray(seed, dtype=np.float64)
    pts = [p.copy()]
    for _ in range(n_max):
        k1 = f(p)
        k2 = f(p + 0.5 * step * k1)
        k3 = f(p + 0.5 * step * k2)
        k4 = f(p + step * k3)
        p = p + step / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)
        if not np.isfinite(p).all() or stop(p):
            break
        pts.append(p.copy())
    pts_arr = np.array(pts)
    speeds = np.linalg.norm(np.array([np.asarray(vec(q), dtype=np.float64) for q in pts_arr]), axis=1)
    return pts_arr, speeds


def _polydata_from_arrays(points: np.ndarray, faces: np.ndarray, speeds: np.ndarray) -> vtk.vtkPolyData:
    pts = vtk.vtkPoints()
    pts.SetData(numpy_support.numpy_to_vtk(points.astype(np.float32), deep=True))
    offsets = np.arange(0, (len(faces) + 1) * 3, 3, dtype=np.int64)
    cells = vtk.vtkCellArray()
    cells.SetData(
        numpy_support.numpy_to_vtkIdTypeArray(offsets, deep=True),
        numpy_support.numpy_to_vtkIdTypeArray(faces.astype(np.int64).ravel(), deep=True),
    )
    poly = vtk.vtkPolyData()
    poly.SetPoints(pts)
    poly.SetPolys(cells)
    spd = numpy_support.numpy_to_vtk(speeds.astype(np.float32), deep=True, array_type=vtk.VTK_FLOAT)
    spd.SetName("Speed")
    poly.GetPointData().SetScalars(spd)
    return poly


def _thick_sheet(grid: np.ndarray, speeds: np.ndarray, half_thickness: float) -> vtk.vtkPolyData:
    """Closed slab around a (n_i, n_j, 3) grid surface: top and bottom offset along the normal, joined
    along the boundary. Used for stream surfaces and ribbons (a ribbon is a 2-row grid), so they are
    watertight like the tubes rather than zero-thickness sheets."""
    ni, nj, _ = grid.shape
    normal = np.cross(np.gradient(grid, axis=1), np.gradient(grid, axis=0))
    normal /= np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-12)
    top = (grid + half_thickness * normal).reshape(-1, 3)
    bottom = (grid - half_thickness * normal).reshape(-1, 3)
    n = ni * nj
    idx = np.arange(n).reshape(ni, nj)
    a, b = idx[:-1, :-1].ravel(), idx[1:, :-1].ravel()
    c, d = idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()
    top_f = np.concatenate([np.stack([a, d, c], 1), np.stack([a, c, b], 1)])  # outward = +normal
    bottom_f = top_f[:, ::-1] + n
    # Boundary edges appear in exactly one top face; keep their direction to wind the side walls
    edges = np.concatenate([top_f[:, [0, 1]], top_f[:, [1, 2]], top_f[:, [2, 0]]])
    key = edges.min(axis=1) * (2 * n + 1) + edges.max(axis=1)
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    u, v = edges[cnt[inv] == 1].T
    side_f = np.concatenate([np.stack([v, u, u + n], 1), np.stack([v, u + n, v + n], 1)])
    faces = np.concatenate([top_f, bottom_f, side_f])
    spd = np.concatenate([speeds.ravel(), speeds.ravel()])
    return _polydata_from_arrays(np.concatenate([top, bottom]), faces, spd)


def _marker(center, radius: float, rgb: tuple[int, int, int] = CP_MARKER_RGB) -> vtk.vtkPolyData:
    sph = vtk.vtkSphereSource()
    sph.SetCenter(*(float(c) for c in center))
    sph.SetRadius(radius)
    sph.SetThetaResolution(24)
    sph.SetPhiResolution(24)
    sph.Update()
    return _bake_constant_rgba(sph.GetOutput(), rgb)


def _rotate(poly: vtk.vtkPolyData, rx: float = 0.0, ry: float = 0.0, rz: float = 0.0) -> vtk.vtkPolyData:
    """Same composition as the arrow-glyph case (RotateX then RotateY on a pre-multiplied transform),
    with an optional in-plane roll applied first to the object (RotateZ last)."""
    tf = vtk.vtkTransform()
    tf.RotateX(rx)
    tf.RotateY(ry)
    tf.RotateZ(rz)
    tpf = vtk.vtkTransformPolyDataFilter()
    tpf.SetTransform(tf)
    tpf.SetInputData(poly)
    tpf.Update()
    return tpf.GetOutput()


def _speed_range(speeds: list[np.ndarray], pct: tuple[float, float] = (5, 95)) -> tuple[float, float]:
    allv = np.concatenate(speeds)
    return float(np.percentile(allv, pct[0])), float(np.percentile(allv, pct[1]))


def _tubes(curves: list[tuple[np.ndarray, np.ndarray]], radius: float, sides: int) -> tuple[vtk.vtkPolyData, list[float]]:
    """Capped speed-coloured tubes along curves, with one colour scale over all of them."""
    vmin, vmax = _speed_range([s for _, s in curves])
    merged = _append_polydatas([_polyline_to_capped_tube(p, s, radius, sides) for p, s in curves])
    return _bake_scalar_rgba(merged, "Speed", vmin, vmax), [vmin, vmax]


def _fibonacci_dirs(n: int) -> np.ndarray:
    k = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * k / n)
    theta = np.pi * (1 + 5**0.5) * k
    return np.stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], axis=1)


def _curl(vec, p: np.ndarray, eps: float = 1e-3) -> np.ndarray:
    jac = np.empty((3, 3))
    for k in range(3):
        dp = np.zeros(3)
        dp[k] = eps
        jac[:, k] = (np.asarray(vec(p + dp)) - np.asarray(vec(p - dp))) / (2 * eps)  # jac[i, k] = dv_i/dx_k
    return np.array([jac[2, 1] - jac[1, 2], jac[0, 2] - jac[2, 0], jac[1, 0] - jac[0, 1]])


def _ribbon_grid(vec, pts: np.ndarray, half_width: float) -> np.ndarray:
    """Stream ribbon edges: the width vector is carried along the curve and turned at half the
    streamwise vorticity per unit time, (omega . t) / (2 |v|) per unit length."""
    t = np.gradient(pts, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    w = np.cross(t[0], [0.0, 1.0, 0.0] if abs(t[0][1]) < 0.9 else [1.0, 0.0, 0.0])
    w /= np.linalg.norm(w)
    widths = [w]
    for k in range(1, len(pts)):
        ds = float(np.linalg.norm(pts[k] - pts[k - 1]))
        speed = max(float(np.linalg.norm(vec(pts[k]))), 1e-6)
        dtheta = 0.5 * float(np.dot(_curl(vec, pts[k]), t[k])) / speed * ds
        w = w - np.dot(w, t[k]) * t[k]
        w /= np.linalg.norm(w)
        w = w * np.cos(dtheta) + np.cross(t[k], w) * np.sin(dtheta)
        widths.append(w)
    wa = np.array(widths)
    return np.stack([pts - half_width * wa, pts + half_width * wa])


# ---------------------------------------------------------------------------
# Case 4: the arrow-glyph dipole drawn as streamtubes (encoding pair with case 3)
# ---------------------------------------------------------------------------
def _dipole_curves() -> list[tuple[np.ndarray, np.ndarray]]:
    def stop(p):
        return (np.linalg.norm(p - DIPOLE_SINK) < 0.12 or abs(p[0]) > 1.3 or abs(p[1]) > 1.0 or abs(p[2]) > 1.0)

    curves = []
    for d in _fibonacci_dirs(18):
        pts, spd = _trace(dipole_field, DIPOLE_SOURCE + 0.14 * d, 0.02, 500, stop)
        if len(pts) >= 10:
            curves.append((pts, spd))
    return curves


def _dipole_tubes(curves: list[tuple[np.ndarray, np.ndarray]], radius: float, sides: int) -> tuple[vtk.vtkPolyData, list[float]]:
    tubes, speed_range = _tubes(curves, radius=radius, sides=sides)
    poles = [_marker(DIPOLE_SOURCE, 0.09, (230, 80, 30)), _marker(DIPOLE_SINK, 0.09, (35, 95, 210))]
    return _rotate(_append_polydatas([tubes, *poles]), rx=14.0, ry=22.0), speed_range  # same pose as case 3


def build_dipole_streamtubes() -> tuple[vtk.vtkPolyData, dict]:
    curves = _dipole_curves()
    combined, speed_range = _dipole_tubes(curves, radius=0.022, sides=14)

    tasks_gt = {
        "case_id": "syn_dipole_streamtubes",
        "title": "3D Dipole Streamtubes",
        "encoding": "streamtubes",
        "pair_case": "syn_arrow_glyphs",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "Two critical points: the orange sphere (left) and the blue sphere (right), the same field and pose as syn_arrow_glyphs.",
            "critical_point_classification": "Left = source (all tubes leave it); right = sink (tubes arrive at it).",
            "advection_tracking": f"{len(curves)} streamtubes leave the source in all 3D directions and arc into the sink; tubes leaving backwards loop wide and some exit the domain.",
            "swirling_detection": "No swirling (irrotational dipole).",
            "speed_comparison": "Fastest (red) next to the two poles and on the axis between them; slowest (blue) on the wide outer arcs.",
        },
        "depth_occlusion_check": "Tubes fan out in front of and behind the pole axis; front and back arcs overlap in the front view and separate when rotated.",
        "expected_challenge": "Same field as the arrow glyphs: tests whether connected tubes keep the depth that disconnected glyphs lose.",
        "speed_range": speed_range,
    }
    return combined, tasks_gt


# ---------------------------------------------------------------------------
# Case 5: the swirl vortex drawn as stream ribbons (encoding pair with case 1)
# ---------------------------------------------------------------------------
def build_vortex_ribbons() -> tuple[vtk.vtkPolyData, dict]:
    def vec(p):
        return np.array(swirl_vortex_field(p[0], p[1], p[2]), dtype=np.float64)

    def stop(p):
        return p[1] > 1.05 or np.hypot(p[0], p[2]) > 1.15

    ribbons, speeds = [], []
    for k in range(6):
        ang = 2.0 * np.pi * k / 6
        pts, spd = _trace(vec, (0.42 * np.cos(ang), -0.95, 0.42 * np.sin(ang)), 0.02, 210, stop)
        ribbons.append((_ribbon_grid(vec, pts, half_width=0.07), np.stack([spd, spd])))
        speeds.append(spd)
    vmin, vmax = _speed_range(speeds)
    merged = _append_polydatas([_thick_sheet(g, s, 0.006) for g, s in ribbons])
    colored = _bake_scalar_rgba(merged, "Speed", vmin, vmax)

    tasks_gt = {
        "case_id": "syn_vortex_ribbons",
        "title": "Swirl Vortex Stream Ribbons",
        "encoding": "stream_ribbons",
        "pair_case": "syn_swirl_vortex",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "No isolated critical point; the same bent vertical vortex core as syn_swirl_vortex.",
            "critical_point_classification": "N/A (vortex core line with upward axial flow).",
            "advection_tracking": "6 ribbons start on a ring at the bottom and spiral counter-clockwise upward without touching.",
            "swirling_detection": "Strong swirl around the vertical core; ribbons also twist about their own centre line (streamwise vorticity).",
            "speed_comparison": "Same speed colouring as syn_swirl_vortex: faster near the core, slower outside.",
        },
        "depth_occlusion_check": "Ribbon segments behind the core are partly hidden by those in front; their twist shows which side faces the viewer.",
        "expected_challenge": "Thin two-sided surfaces: generators may thicken them into tubes, fuse neighbours, or drop the twist.",
        "speed_range": [vmin, vmax],
    }
    return colored, tasks_gt


# ---------------------------------------------------------------------------
# Cases 6 and 7: one Burgers-type vortex as a stream surface and as dense cone glyphs
# ---------------------------------------------------------------------------
def burgers_vortex_field(x, y, z):
    """Upward vortex with a smooth core (tangential speed 0 on the axis) and mild inflow."""
    r2 = x**2 + z**2 + 1e-9
    r = np.sqrt(r2)
    vt = 0.6 * (1.0 - np.exp(-r2 / 0.15)) / r
    vr = -0.15 * r
    vx = -vt * z / r + vr * x / r
    vz = vt * x / r + vr * z / r
    vy = 0.5 + 0.0 * x
    return vx, vy, vz


def build_stream_surface() -> tuple[vtk.vtkPolyData, dict]:
    def vec(p):
        return np.array(burgers_vortex_field(p[0], p[1], p[2]), dtype=np.float64)

    # A radial rake at the bottom, integrated in time (not arc length) so the curves stay in step;
    # vy is constant, so all reach the top together after 3.6 s.
    rows = [_trace(vec, (r0, -0.9, 0.0), 0.02, 180, lambda p: False, arc_length=False)
            for r0 in np.linspace(0.06, 0.85, 28)]
    grid = np.stack([p for p, _ in rows])
    speeds = np.stack([s for _, s in rows])
    vmin, vmax = _speed_range([speeds.ravel()])
    sheet = _bake_scalar_rgba(_thick_sheet(grid, speeds, 0.008), "Speed", vmin, vmax)
    combined = _rotate(sheet, rx=12.0)

    tasks_gt = {
        "case_id": "syn_stream_surface",
        "title": "Spiral Stream Surface in a Vortex",
        "encoding": "stream_surface",
        "pair_case": "syn_vortex_cone_glyphs",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "No isolated critical point; vertical vortex core line through the spiral's centre.",
            "critical_point_classification": "N/A (vortex core line with upward axial flow).",
            "advection_tracking": "The surface is swept upward from a radial rake at the bottom; its inner edge (on the axis) winds about 2.3 turns and its outer edge about half a turn, so the sheet twists around the axis and narrows upward.",
            "swirling_detection": "Counter-clockwise swirl about the vertical axis (seen from above).",
            "speed_comparison": "Faster (warm) in the middle band of radii where tangential speed peaks; slowest (blue) on the inner edge near the axis.",
        },
        "depth_occlusion_check": "The sheet passes in front of and behind the axis; the front view shows overlapping turns that separate when rotated.",
        "expected_challenge": "A self-occluding thin sheet: generators may fill between the turns into a solid cone or flatten the twist.",
        "speed_range": [vmin, vmax],
    }
    return combined, tasks_gt


def build_vortex_cone_glyphs() -> tuple[vtk.vtkPolyData, dict]:
    pts = vtk.vtkPoints()
    vecs = vtk.vtkFloatArray()
    vecs.SetNumberOfComponents(3)
    vecs.SetName("Velocity")
    spds = vtk.vtkFloatArray()
    spds.SetName("Speed")
    grid = np.linspace(-0.9, 0.9, 7)
    for x in grid:
        for y in grid:
            for z in grid:
                v = np.array(burgers_vortex_field(x, y, z), dtype=np.float64)
                pts.InsertNextPoint(x, y, z)
                vecs.InsertNextTuple3(*v)
                spds.InsertNextValue(float(np.linalg.norm(v)))
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(pts)
    cloud.GetPointData().SetVectors(vecs)
    cloud.GetPointData().SetScalars(spds)

    cone = vtk.vtkConeSource()
    cone.SetResolution(16)
    cone.SetHeight(1.0)
    cone.SetRadius(0.28)
    cone.CappingOn()
    glyph = vtk.vtkGlyph3D()
    glyph.SetSourceConnection(cone.GetOutputPort())
    glyph.SetInputData(cloud)
    glyph.SetVectorModeToUseVector()
    glyph.OrientOn()
    glyph.SetScaleModeToDataScalingOff()
    glyph.SetScaleFactor(0.14)
    glyph.Update()
    raw = glyph.GetOutput()
    spd = numpy_support.vtk_to_numpy(raw.GetPointData().GetArray("Speed"))
    vmin, vmax = float(np.percentile(spd, 5)), float(np.percentile(spd, 95))
    combined = _rotate(_bake_scalar_rgba(raw, "Speed", vmin, vmax), rx=12.0)  # same pose as case 6

    tasks_gt = {
        "case_id": "syn_vortex_cone_glyphs",
        "title": "Vortex Cone Glyphs (7x7x7)",
        "encoding": "cone_glyphs",
        "pair_case": "syn_stream_surface",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "No isolated critical point; the vertical column of cones in the middle marks the vortex core line.",
            "critical_point_classification": "N/A (vortex core line with upward axial flow).",
            "advection_tracking": "Cones point upward along the core and turn increasingly sideways (counter-clockwise) away from it: particles rise while circling the axis.",
            "swirling_detection": "Counter-clockwise swirl about the vertical axis (seen from above).",
            "speed_comparison": "Fastest (warm) cones at about 0.4 from the axis; the core column and the far corners are slower (blue/cyan).",
        },
        "depth_occlusion_check": "343 separate cones on 7 depth layers; front cones hide parts of those behind.",
        "expected_challenge": "Dense small glyphs (343 vs the 80 arrows of syn_arrow_glyphs): expect fusing into a block or a flat relief.",
        "speed_range": [vmin, vmax],
    }
    return combined, tasks_gt


# ---------------------------------------------------------------------------
# Case 8: saddle + sink node joined by thin streamlines (lines encoding)
# ---------------------------------------------------------------------------
SADDLE_NODE_A = 0.5


def saddle_node_field(p: np.ndarray) -> np.ndarray:
    """x' = x^2 - a^2, y' = -y, z' = -0.6 z: a sink node at x = -a and a saddle at x = +a."""
    return np.array([p[0] ** 2 - SADDLE_NODE_A**2, -p[1], -0.6 * p[2]])


def build_saddle_node_lines() -> tuple[vtk.vtkPolyData, dict]:
    sink = np.array([-SADDLE_NODE_A, 0.0, 0.0])
    saddle = np.array([SADDLE_NODE_A, 0.0, 0.0])

    def stop(p):
        return (np.linalg.norm(p - sink) < 0.04 or abs(p[0]) > 1.0 or abs(p[1]) > 1.0 or abs(p[2]) > 1.0)

    seeds = []
    for x0, phase in ((SADDLE_NODE_A - 0.04, 0.0), (SADDLE_NODE_A + 0.04, np.pi / 8)):  # either side of the saddle's stable plane
        seeds += [(x0, 0.9 * np.cos(phase + k * np.pi / 4), 0.9 * np.sin(phase + k * np.pi / 4)) for k in range(8)]
    seeds += [(-1.0, 0.5 * np.cos(k * np.pi / 3 + 0.3), 0.5 * np.sin(k * np.pi / 3 + 0.3)) for k in range(6)]
    curves = [c for c in (_trace(saddle_node_field, s, 0.015, 500, stop) for s in seeds) if len(c[0]) >= 10]
    lines, speed_range = _tubes(curves, radius=0.008, sides=8)
    markers = [_marker(sink, 0.035), _marker(saddle, 0.035)]
    combined = _rotate(_append_polydatas([lines, *markers]), rx=12.0, ry=-20.0)

    tasks_gt = {
        "case_id": "syn_saddle_node_lines",
        "title": "Saddle and Sink Node (Thin Streamlines)",
        "encoding": "streamlines",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "Two critical points, both marked by small grey spheres on the horizontal axis: left at x = -0.5 and right at x = +0.5.",
            "critical_point_classification": "Left = sink node (every line ends there, no swirl); right = saddle (lines arrive in its vertical plane and leave along the axis, to the left or to the right).",
            "advection_tracking": f"{len(curves)} thin lines: 8 converge on the saddle and turn left into the sink, 8 converge on it and turn right out of the domain, 6 enter from the far left straight into the sink.",
            "swirling_detection": "No swirling (real eigenvalues only).",
            "speed_comparison": "Near-zero speed (blue) at both critical points; fastest (red) at the far right exit and at the outer starts of the incoming lines.",
        },
        "depth_occlusion_check": "Lines converge from a ring in depth around the axis; front and back lines overlap in the front view.",
        "expected_challenge": "Thin lines (not tubes) like most real figures: generators may drop them, fuse them into a sheet, or thicken them.",
        "speed_range": speed_range,
    }
    return combined, tasks_gt


# ---------------------------------------------------------------------------
# Case 9: spiral saddle (focus-saddle) critical point as streamtubes
# ---------------------------------------------------------------------------
def spiral_saddle_field(p: np.ndarray) -> np.ndarray:
    """Spirals inward about the vertical axis while being pushed out along it (eigenvalues -0.3 +- 2.5i, 0.7)."""
    x, y, z = p
    return np.array([-0.3 * x - 2.5 * z, 0.7 * y, 2.5 * x - 0.3 * z])


def build_spiral_saddle() -> tuple[vtk.vtkPolyData, dict]:
    def stop(p):
        return abs(p[1]) > 0.75 or np.hypot(p[0], p[2]) > 1.1

    seeds = [(0.85 * np.cos(a), y0, 0.85 * np.sin(a))
             for y0, off in ((0.05, 0.0), (-0.05, np.pi / 4)) for a in off + np.arange(4) * np.pi / 2]
    curves = [_trace(spiral_saddle_field, s, 0.02, 500, stop) for s in seeds]
    tubes, speed_range = _tubes(curves, radius=0.022, sides=14)
    # Axis tilted 20 deg in the image plane: a flat ring at the bounding radius would otherwise touch
    # the frame edges after unit-sphere normalization
    combined = _rotate(_append_polydatas([tubes, _marker((0, 0, 0), 0.05)]), rx=15.0, rz=20.0)

    tasks_gt = {
        "case_id": "syn_spiral_saddle",
        "title": "Spiral Saddle Critical Point (Streamtubes)",
        "encoding": "streamtubes",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "One critical point at the centre (grey sphere).",
            "critical_point_classification": "Spiral saddle (focus-saddle): flow spirals in toward it in its equatorial plane and leaves along its axis (tilted about 20 deg from vertical).",
            "advection_tracking": "8 tubes start on the outer ring just above and below the centre plane, spiral inward about 1.5 turns, and leave upward (4) or downward (4).",
            "swirling_detection": "Strong swirl about the vertical axis.",
            "speed_comparison": "Fastest (red) on the outer ring where the tubes start; slowest (blue) near the centre, speeding up again toward the top and bottom.",
        },
        "depth_occlusion_check": "Two opposite funnels meet at the centre; the spirals pass in front of and behind the axis.",
        "expected_challenge": "Two cone-like funnels invite filling into a solid hourglass; the in/out direction is only shown by colour.",
        "speed_range": speed_range,
    }
    return combined, tasks_gt


# ---------------------------------------------------------------------------
# Case 10: Lorenz attractor trajectories as thin tangled lines
# ---------------------------------------------------------------------------
def lorenz_field(p: np.ndarray, sigma: float = 10.0, rho: float = 28.0, beta: float = 8.0 / 3.0) -> np.ndarray:
    x, y, z = p
    return np.array([sigma * (y - x), x * (rho - z) - y, x * y - beta * z])


def build_lorenz_tangle() -> tuple[vtk.vtkPolyData, dict]:
    curves = []
    for seed in ((1.0, 1.0, 20.0), (-5.0, -3.0, 25.0), (8.0, 10.0, 15.0)):
        pts, spd = _trace(lorenz_field, seed, 0.004, 2000, lambda p: False, arc_length=False)
        pts, spd = pts[500::3], spd[500::3]  # drop the 2-time-unit transient, keep 6 time units
        # Lorenz (x, y, z) -> scene (x, z up, y in depth), centred on the attractor
        curves.append((np.stack([pts[:, 0], pts[:, 2] - 25.0, pts[:, 1]], axis=1) / 22.0, spd))
    lines, speed_range = _tubes(curves, radius=0.008, sides=8)

    tasks_gt = {
        "case_id": "syn_lorenz_tangle",
        "title": "Lorenz Attractor Tangle (Thin Lines)",
        "encoding": "streamlines",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "Three critical points, not marked: the centres of the two lobes (unstable foci) and a saddle at the origin below between them.",
            "critical_point_classification": "Lobe centres = unstable spiral foci; origin = saddle.",
            "advection_tracking": "3 long trajectories circle one lobe, switch to the other at irregular times, and stay on the two-lobed attractor.",
            "swirling_detection": "Swirling around each lobe centre.",
            "speed_comparison": "Fastest (red) on the wide outer swings of each lobe; slowest (blue) near the top and bottom of the loops.",
        },
        "depth_occlusion_check": "The two lobes lie in different tilted planes; loops cross in the front view and separate in depth when rotated.",
        "expected_challenge": "A dense tangle of thin lines: generators may fuse the loops into two solid discs or a sheet.",
        "speed_range": speed_range,
    }
    return lines, tasks_gt


# ---------------------------------------------------------------------------
# Cases 13-17: fill the encoding grid (3 fields x thin lines / tubes / glyphs), so encoding can be
# compared on one field and line width separated from glyphs. Lines are tubes of radius 0.008 like
# the saddle-node and Lorenz lines; every scene keeps the pose of its field's existing scenes.
# ---------------------------------------------------------------------------
def build_dipole_lines() -> tuple[vtk.vtkPolyData, dict]:
    curves = _dipole_curves()
    combined, speed_range = _dipole_tubes(curves, radius=0.008, sides=8)
    tasks_gt = {
        "case_id": "syn_dipole_lines",
        "title": "3D Dipole (Thin Streamlines)",
        "encoding": "streamlines",
        "pair_case": "syn_dipole_streamtubes",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "Two critical points: the orange sphere (left) and the blue sphere (right), the same field and pose as syn_arrow_glyphs.",
            "critical_point_classification": "Left = source (all lines leave it); right = sink (lines arrive at it).",
            "advection_tracking": f"{len(curves)} thin lines leave the source in all 3D directions and arc into the sink (the curves of syn_dipole_streamtubes).",
            "swirling_detection": "No swirling (irrotational dipole).",
            "speed_comparison": "Fastest (red) next to the two poles and on the axis between them; slowest (blue) on the wide outer arcs.",
        },
        "depth_occlusion_check": "Lines fan out in front of and behind the pole axis; front and back arcs overlap in the front view and separate when rotated.",
        "expected_challenge": "The streamtube dipole with lines a third as thick: tests whether line width alone changes the depth a generator keeps.",
        "speed_range": speed_range,
    }
    return combined, tasks_gt


def build_swirl_vortex_lines() -> tuple[vtk.vtkPolyData, dict]:
    colored, vmin, vmax = _swirl_vortex_tubes(tube_radius=0.008, sides=8)
    tasks_gt = {
        "case_id": "syn_swirl_vortex_lines",
        "title": "Swirl Vortex (Thin Streamlines)",
        "encoding": "streamlines",
        "pair_case": "syn_swirl_vortex",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "No isolated 3D stagnation point; continuous curved vortex core axis along Y.",
            "critical_point_classification": "N/A (helical vortex core line, non-zero axial upward velocity).",
            "advection_tracking": "14 thin lines spiral counter-clockwise upward from y=-0.95 to y=+1.1 without crossing (the curves of syn_swirl_vortex).",
            "swirling_detection": "Strong counter-clockwise swirling/vorticity around the curved central axis.",
            "speed_comparison": "Inner lines are faster (warm orange/red) than the outer flared lines (cool blue/cyan).",
        },
        "depth_occlusion_check": "The inner spiral wraps inside the outer helix; lines in front cross those behind in the front view and separate when rotated.",
        "expected_challenge": "The pilot vortex with lines a quarter as thick as its tubes: tests whether thin lines lose the depth tubes keep.",
        "speed_range": [vmin, vmax],
    }
    return colored, tasks_gt


def _rotation(rx: float, ry: float) -> np.ndarray:
    a, b = np.radians(rx), np.radians(ry)
    rot_x = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    rot_y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    return rot_x @ rot_y


def build_swirl_vortex_arrows() -> tuple[vtk.vtkPolyData, dict]:
    """The swirl vortex as 80 arrows like the dipole's. The scene keeps the tubes' pose; only the
    sampling grid is turned (14 deg about x, 22 deg about y), so arrows don't hide behind each other."""
    rot = _rotation(14.0, 22.0)
    grid = np.array([[x, y, z] for x in np.linspace(-0.66, 0.66, 4)
                     for y in np.linspace(-0.9, 0.9, 5) for z in np.linspace(-0.66, 0.66, 4)]) @ rot.T
    pts = vtk.vtkPoints()
    vecs = vtk.vtkFloatArray()
    vecs.SetNumberOfComponents(3)
    vecs.SetName("Velocity")
    spds = vtk.vtkFloatArray()
    spds.SetName("Speed")
    for p in grid:
        v = np.array(swirl_vortex_field(p[0], p[1], p[2]), dtype=np.float64)
        pts.InsertNextPoint(*p)
        vecs.InsertNextTuple3(*v)
        spds.InsertNextValue(float(np.linalg.norm(v)))
    cloud = vtk.vtkPolyData()
    cloud.SetPoints(pts)
    cloud.GetPointData().SetVectors(vecs)
    cloud.GetPointData().SetScalars(spds)

    arrow = vtk.vtkArrowSource()  # the dipole arrows' shape and size
    arrow.SetTipResolution(18)
    arrow.SetShaftResolution(14)
    arrow.SetTipLength(0.38)
    arrow.SetTipRadius(0.14)
    arrow.SetShaftRadius(0.055)
    glyph = vtk.vtkGlyph3D()
    glyph.SetSourceConnection(arrow.GetOutputPort())
    glyph.SetInputData(cloud)
    glyph.SetVectorModeToUseVector()
    glyph.OrientOn()
    glyph.SetScaleModeToDataScalingOff()
    glyph.SetScaleFactor(0.28)
    glyph.Update()
    raw = glyph.GetOutput()
    spd = numpy_support.vtk_to_numpy(raw.GetPointData().GetArray("Speed"))
    vmin, vmax = float(np.percentile(spd, 5)), float(np.percentile(spd, 95))
    colored = _bake_scalar_rgba(raw, "Speed", vmin, vmax)

    tasks_gt = {
        "case_id": "syn_swirl_vortex_arrows",
        "title": "Swirl Vortex Arrow Glyphs (80)",
        "encoding": "arrow_glyphs",
        "pair_case": "syn_swirl_vortex",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "No isolated 3D stagnation point; the arrows circle a curved vertical core line.",
            "critical_point_classification": "N/A (vortex core line with upward axial flow).",
            "advection_tracking": "Arrows point upward and counter-clockwise around the core: particles rise while circling it, as along the swirl-vortex tubes.",
            "swirling_detection": "Strong counter-clockwise swirl around the vertical core (seen from above).",
            "speed_comparison": "Arrows near the core are fastest (warm); those farthest from it are slowest (blue).",
        },
        "depth_occlusion_check": "80 separate arrows on a tilted 4 x 5 x 4 grid, with open space between every glyph.",
        "expected_challenge": "The swirl vortex as sparse glyphs, like the 80 dipole arrows: tests whether glyphs lose the depth its tubes keep.",
        "speed_range": [vmin, vmax],
    }
    return colored, tasks_gt


def _burgers_curves() -> list[tuple[np.ndarray, np.ndarray]]:
    """14 streamlines of the Burgers-type vortex from two rings at the bottom (6 at r 0.35, 8 at r 0.85).

    The outer ring reaches as far out as the stream surface's rake (0.06-0.85), so the front view has
    the depth range the depth probe needs (rings at 0.25 / 0.6 gave a narrow funnel with 3 clear
    front-view depth pairs on the tubes)."""
    def vec(p):
        return np.array(burgers_vortex_field(p[0], p[1], p[2]), dtype=np.float64)

    def stop(p):
        return p[1] > 0.9 or np.hypot(p[0], p[2]) > 1.0

    seeds = [(r * np.cos(a), -0.9, r * np.sin(a))
             for r, n, off in ((0.35, 6, 0.0), (0.85, 8, 0.25)) for a in off + 2.0 * np.pi * np.arange(n) / n]
    return [_trace(vec, s, 0.02, 600, stop) for s in seeds]


def _burgers_tasks(case_id: str, title: str, encoding: str, noun: str, challenge: str, speed_range: list[float]) -> dict:
    return {
        "case_id": case_id,
        "title": title,
        "encoding": encoding,
        "pair_case": "syn_stream_surface",
        "forsberg_chen_laidlaw_2009_tasks": {
            "critical_point_detection": "No isolated critical point; vertical vortex core line through the centre (the vortex of syn_stream_surface and syn_vortex_cone_glyphs).",
            "critical_point_classification": "N/A (vortex core line with upward axial flow).",
            "advection_tracking": f"14 {noun} start on two rings at the bottom (6 inner, 8 outer) and spiral counter-clockwise upward while drifting toward the axis; the inner ones wind about 1.8 turns, the outer ones about 0.8.",
            "swirling_detection": "Counter-clockwise swirl about the vertical axis (seen from above).",
            "speed_comparison": "The rings swap: near the bottom the inner ring is faster (warmer); going up it slows (bluest at the top) while the outer ring speeds up, so at the top the outer ring is fastest (warm).",
        },
        "depth_occlusion_check": f"The {noun} pass in front of and behind the axis; the front view shows crossing spirals that separate when rotated.",
        "expected_challenge": challenge,
        "speed_range": speed_range,
    }


def build_burgers_tubes() -> tuple[vtk.vtkPolyData, dict]:
    tubes, speed_range = _tubes(_burgers_curves(), radius=0.022, sides=14)
    tasks_gt = _burgers_tasks("syn_burgers_tubes", "Burgers Vortex Streamtubes", "streamtubes", "tubes",
                              "The vortex of the stream surface and the cone glyphs as streamtubes: completes its encoding row.",
                              speed_range)
    return _rotate(tubes, rx=12.0), tasks_gt  # same pose as cases 6 and 7


def build_burgers_lines() -> tuple[vtk.vtkPolyData, dict]:
    lines, speed_range = _tubes(_burgers_curves(), radius=0.008, sides=8)
    tasks_gt = _burgers_tasks("syn_burgers_lines", "Burgers Vortex (Thin Streamlines)", "streamlines", "thin lines",
                              "The Burgers vortex tubes at a third of the width: tests whether line width alone changes the depth kept.",
                              speed_range)
    return _rotate(lines, rx=12.0), tasks_gt


# ---------------------------------------------------------------------------
# Registry. Clutter variants reuse their base builder (same ground truth); generate_gt adds the
# clutter to the input render only.
# ---------------------------------------------------------------------------
INPUT_CLUTTER = "bounding-box outline, 3D axes with ticks and labels, speed colour bar, panel label"

SYNTHETIC_CASES: dict[str, dict] = {
    "syn_swirl_vortex": {"builder": build_swirl_vortex},
    "syn_curved_stent_flow": {"builder": build_curved_stent_flow},
    "syn_arrow_glyphs": {"builder": build_arrow_glyphs},
    "syn_dipole_streamtubes": {"builder": build_dipole_streamtubes},
    "syn_vortex_ribbons": {"builder": build_vortex_ribbons},
    "syn_stream_surface": {"builder": build_stream_surface},
    "syn_vortex_cone_glyphs": {"builder": build_vortex_cone_glyphs},
    "syn_saddle_node_lines": {"builder": build_saddle_node_lines},
    "syn_spiral_saddle": {"builder": build_spiral_saddle},
    "syn_lorenz_tangle": {"builder": build_lorenz_tangle},
    "syn_swirl_vortex_clutter": {"builder": build_swirl_vortex, "base": "syn_swirl_vortex",
                                 "clutter": {"label": "(a)"}},
    "syn_saddle_node_lines_clutter": {"builder": build_saddle_node_lines, "base": "syn_saddle_node_lines",
                                      "clutter": {"label": "(b)"}},
    "syn_dipole_lines": {"builder": build_dipole_lines},
    "syn_swirl_vortex_lines": {"builder": build_swirl_vortex_lines},
    "syn_swirl_vortex_arrows": {"builder": build_swirl_vortex_arrows},
    "syn_burgers_lines": {"builder": build_burgers_lines},
    "syn_burgers_tubes": {"builder": build_burgers_tubes},
}

# The encoding x shading set: one field per row, one encoding per column. Each scene is also rendered
# flat-shaded (render_shading_inputs.py) on the same ground truth, so shading is the only change.
CUE_GRID: dict[tuple[str, str], str] = {
    ("dipole", "lines"): "syn_dipole_lines",
    ("dipole", "tubes"): "syn_dipole_streamtubes",
    ("dipole", "glyphs"): "syn_arrow_glyphs",
    ("swirl vortex", "lines"): "syn_swirl_vortex_lines",
    ("swirl vortex", "tubes"): "syn_swirl_vortex",
    ("swirl vortex", "glyphs"): "syn_swirl_vortex_arrows",
    ("Burgers vortex", "lines"): "syn_burgers_lines",
    ("Burgers vortex", "tubes"): "syn_burgers_tubes",
    ("Burgers vortex", "glyphs"): "syn_vortex_cone_glyphs",
}

PILOT_CASES = {k: SYNTHETIC_CASES[k]["builder"] for k in ("syn_swirl_vortex", "syn_curved_stent_flow", "syn_arrow_glyphs")}
