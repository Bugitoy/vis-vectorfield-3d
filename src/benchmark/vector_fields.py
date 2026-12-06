"""Step 1.2: Analytical 3D vector fields and VTK mesh builders for the Pass 1 benchmark.

Each builder returns:
  - polydata: vtkPolyData (triangulated, closed/capped, with an 'RGBA' uint8 vertex color array)
  - tasks_gt: dict of ground-truth answers aligned with Forsberg, Chen & Laidlaw (IEEE TVCG 2009)
              plus our separate 3D spatial depth / occlusion check.

Pass 1 pilot cases (3 contrasting topologies):
  1. syn_swirl_vortex       : Thin helical streamtubes with open interior gaps (CappingOn)
  2. syn_curved_stent_flow  : Helical streamtubes inside an open curved stent ring frame
  3. syn_arrow_glyphs       : Disconnected 3D velocity arrow glyphs on a 3D source-sink dipole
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
def build_swirl_vortex() -> tuple[vtk.vtkPolyData, dict]:
    """Helical upward tornado/vortex with open interior spacing and radial speed gradient."""
    def vortex_vec(x, y, z):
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

    field = _make_image_vector_field(48, (-1.2, 1.2, -1.1, 1.1, -1.2, 1.2), vortex_vec)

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
    tube.SetRadius(0.032)
    tube.SetNumberOfSides(18)
    tube.CappingOn()  # Watertight capped streamtubes
    tube.Update()

    raw_poly = tube.GetOutput()
    spd = numpy_support.vtk_to_numpy(raw_poly.GetPointData().GetArray("Speed"))
    vmin, vmax = float(np.percentile(spd, 5)), float(np.percentile(spd, 95))
    colored = _bake_scalar_rgba(raw_poly, "Speed", vmin, vmax)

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
    }
    return colored, tasks_gt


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
    }
    return combined, tasks_gt


# ---------------------------------------------------------------------------
# Case 3: 3D Dipole Vector-Field Arrow Glyphs (Disconnected Discrete 3D Arrows)
# ---------------------------------------------------------------------------
def build_arrow_glyphs() -> tuple[vtk.vtkPolyData, dict]:
    """3D source-sink dipole rendered as discrete oriented, speed-colored 3D arrow glyphs."""
    p_src = np.array([-0.52, 0.0, 0.0], dtype=np.float64)
    p_snk = np.array([+0.52, 0.0, 0.0], dtype=np.float64)

    def dipole_vec(pt: np.ndarray) -> np.ndarray:
        r1 = pt - p_src
        r2 = pt - p_snk
        d1 = np.linalg.norm(r1)
        d2 = np.linalg.norm(r2)
        v = r1 / (d1**3 + 0.08) - r2 / (d2**3 + 0.08)
        return v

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
    }
    return combined, tasks_gt


PILOT_CASES = {
    "syn_swirl_vortex": build_swirl_vortex,
    "syn_curved_stent_flow": build_curved_stent_flow,
    "syn_arrow_glyphs": build_arrow_glyphs,
}
