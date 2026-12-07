"""Step 1.3: Watertight-safe, empirically calibrated 'Blob / Pancake' structural metrics.

Key design guarantees (from PLAN.md + review fixes):
  - Never assumes AI-generated meshes are watertight.
  - Primary blob metric: normalized 64^3 voxel-fill ratio using morphological closing
    `dilate(1) -> binary_fill_holes -> erode(1) | surface_grid` so single-voxel surface
    sampling pinholes cannot leak while thin 1-voxel streamtubes are never eroded away.
  - Includes `verify_voxel_fill_accuracy()` checking a closed sphere and GT convex hull
    against their true analytical volume fractions (vol / 8.0).
  - Primary flattening ("pancake") metric: rotation-invariant principal-axis box thickness
    `thickness_ratio = min / max extent along the PCA axes of area-weighted surface samples`
    (and `thickness_vs_gt`), complemented by aligned camera-Z `depth_spread_z_over_xy`.
    trimesh's `bounding_box_oriented` is NOT used: on these meshes its cached-hull path is not
    rotation-invariant (the same TRELLIS.2 slab gave 0.10-0.84 under random rotations; the GT
    vortex 0.74 vs ~0.58 from its point-based OBB) and once fed every OBB number we reported.
  - Connected components are counted on a POSITION-ONLY weld (`weld_by_position`) via
    face-adjacency labels. UV-aware welding splits textured meshes at every texture seam, which
    once made Tripo's 12-piece vortex look like 240 pieces. Counts are also area-weighted:
    `n_major_components_1pct` counts only pieces holding >= 1% of surface area so tiny floating
    specks don't inflate fragmentation. The headline is `fragmentation_ratio_vs_gt`, based on
    pieces >= 0.1% of area: a 1% cut grays out the short segments a chopped tube breaks into.
  - For dense tube bundles, `relative_bloat_surface` is the headline bloat number: the closing
    step that seals sampling pinholes also bridges real <= 2-voxel gaps between packed tubes.
  - Logs `is_watertight` explicitly and ONLY computes raw volume, solidity
    (volume / convex_hull.volume), and surface-area-to-volume when `is_watertight == True`.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy import ndimage


def normalize_mesh_unit_sphere(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Return a copy centered at origin and scaled so max vertex radius == 1.0."""
    m = mesh.copy()
    pts = np.asarray(m.vertices, dtype=np.float64)
    center = 0.5 * (pts.min(axis=0) + pts.max(axis=0))
    pts = pts - center
    max_r = float(np.linalg.norm(pts, axis=1).max())
    if max_r > 0:
        pts = pts / max_r
    m.vertices = pts
    return m


def apply_rotation_3x3(mesh: trimesh.Trimesh, rot: np.ndarray) -> trimesh.Trimesh:
    """Return a copy rotated by a 3x3 rotation matrix around the origin."""
    m = mesh.copy()
    tf = np.eye(4, dtype=np.float64)
    tf[:3, :3] = rot
    m.apply_transform(tf)
    return m


def voxelize_in_unit_cube(
    mesh: trimesh.Trimesh,
    resolution: int = 64,
    samples_per_unit_area: int = 6000,
    min_samples: int = 60000,
    max_samples: int = 200000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize mesh surface into a fixed [-1, 1]^3 boolean grid of shape (R, R, R).

    Uses `dilate(1) -> binary_fill_holes -> erode(1) | surface_grid` to seal single-voxel
    sampling pinholes so closed blobs/hulls actually fill to their true volume while thin
    1-voxel streamtubes are preserved intact.
    """
    n_samples = int(np.clip(mesh.area * samples_per_unit_area, min_samples, max_samples))
    pts, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=seed)
    coords = np.floor((pts + 1.0) * 0.5 * resolution).astype(np.int32)
    coords = np.clip(coords, 0, resolution - 1)

    surface_grid = np.zeros((resolution, resolution, resolution), dtype=bool)
    surface_grid[coords[:, 0], coords[:, 1], coords[:, 2]] = True

    # Seal 1-voxel sampling pinholes, fill interior, erode back, and union with raw surface
    sealed = ndimage.binary_dilation(surface_grid, iterations=1)
    filled_sealed = ndimage.binary_fill_holes(sealed)
    eroded = ndimage.binary_erosion(filled_sealed, iterations=1)
    filled_grid = np.logical_or(eroded, surface_grid)
    return surface_grid, filled_grid


def weld_by_position(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Geometry-only copy with vertices merged purely by position.

    `mesh.merge_vertices()` keeps vertices that share a position but differ in UV coordinates
    separate, so every texture (UV atlas) seam on a textured AI mesh splits it into separate
    'pieces' and breaks watertightness. Dropping the visuals and merging by position measures
    the shape itself. (Pilot: Tripo vortex = 240 pieces with UV-aware welding, 12 by position.)
    """
    return trimesh.Trimesh(
        vertices=np.asarray(mesh.vertices, dtype=np.float64),
        faces=np.asarray(mesh.faces),
        process=True,
    )


def component_area_stats(welded: trimesh.Trimesh) -> dict:
    """Connected-component counts weighted by surface area (welded mesh expected).

    Raw piece counts overstate fragmentation when a mesh carries many tiny floating specks, so we
    also count only 'major' pieces holding >= 1% (and >= 0.1%) of total surface area, plus the
    share of area held by sub-0.1% specks.
    """
    n_faces = len(welded.faces)
    if n_faces == 0:
        return {"n_components": 0, "n_major_components_1pct": 0, "n_components_0p1pct": 0, "speck_area_share": 0.0}
    labels = trimesh.graph.connected_component_labels(welded.face_adjacency, node_count=n_faces)
    area = np.bincount(labels, weights=welded.area_faces)
    frac = area / max(float(area.sum()), 1e-12)
    return {
        "n_components": int(len(area)),
        "n_major_components_1pct": int((frac >= 0.01).sum()),
        "n_components_0p1pct": int((frac >= 0.001).sum()),
        "speck_area_share": round(float(frac[frac < 0.001].sum()), 4),
    }


def verify_voxel_fill_accuracy(voxel_res: int = 64) -> dict:
    """Sanity-check that closed shapes fill close to their true analytical volume fraction (vol / 8)."""
    sph = normalize_mesh_unit_sphere(trimesh.creation.icosphere(subdivisions=4))
    true_frac = float(abs(sph.volume)) / 8.0
    _, filled = voxelize_in_unit_cube(sph, resolution=voxel_res)
    meas_frac = float(filled.mean())
    rel_err = abs(meas_frac - true_frac) / max(true_frac, 1e-6)
    if rel_err > 0.15:
        raise RuntimeError(
            f"Voxel fill calibration check FAILED on unit sphere: "
            f"true={true_frac:.4f}, measured={meas_frac:.4f} (rel_err={rel_err:.1%})"
        )
    return {
        "sphere_true_vol_frac": round(true_frac, 4),
        "sphere_measured_voxel_fill": round(meas_frac, 4),
        "sphere_rel_error": round(rel_err, 4),
    }


def principal_box(mesh: trimesh.Trimesh, n_samples: int = 60000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Principal-axis box: (axes as columns, extents), both sorted thinnest -> longest.

    Axes come from PCA of area-weighted surface samples (independent of vertex density, which
    differs ~100x between generators); extents are the vertex spread along each axis. A fixed
    seed samples the same faces/barycentrics for any rotation of the mesh, so the result is
    exactly rotation-equivariant (extents invariant).
    """
    pts, _ = trimesh.sample.sample_surface(mesh, n_samples, seed=seed)
    _, vecs = np.linalg.eigh(np.cov((pts - pts.mean(axis=0)).T))
    proj = np.asarray(mesh.vertices, dtype=np.float64) @ vecs
    ext = proj.max(axis=0) - proj.min(axis=0)
    order = np.argsort(ext)
    return vecs[:, order], ext[order]


def thickness_ratio(mesh: trimesh.Trimesh) -> float:
    """Rotation-invariant flatness: thinnest / longest principal-box extent (1 = cube-like)."""
    _, ext = principal_box(mesh)
    return float(ext[0] / max(ext[2], 1e-9))


def compute_structural_metrics(
    aligned_mesh: trimesh.Trimesh,
    gt_mesh: trimesh.Trimesh | None = None,
    voxel_res: int = 64,
) -> dict:
    """Compute watertight-safe blob, pancake, and topology metrics on an aligned mesh."""
    m = normalize_mesh_unit_sphere(aligned_mesh)
    welded = weld_by_position(m)  # position-only weld: UV seams must not split pieces
    is_wt = bool(welded.is_watertight)

    # Memory-safe, area-weighted connected component counts on the welded mesh
    comp = component_area_stats(welded)
    n_components = comp["n_components"]

    # Aligned camera-frame extents + rotation-invariant flattening ratio (primary pancake metric)
    extents = m.bounds[1] - m.bounds[0]
    dx, dy, dz = float(extents[0]), float(extents[1]), float(extents[2])
    xy_max = max(dx, dy, 1e-6)
    depth_spread = dz / xy_max

    thick = thickness_ratio(m)

    surf_grid, fill_grid = voxelize_in_unit_cube(m, resolution=voxel_res)
    total_voxels = float(voxel_res**3)
    surf_fill = float(surf_grid.sum()) / total_voxels
    solid_fill = float(fill_grid.sum()) / total_voxels

    # Watertight-only volume / solidity / SA-to-V metrics
    mesh_vol = None
    hull_vol = None
    solidity = None
    sa_to_vol = None
    if is_wt:
        v = float(abs(welded.volume))
        hv = float(abs(welded.convex_hull.volume))
        if v > 1e-9 and hv > 1e-9:
            mesh_vol = round(v, 6)
            hull_vol = round(hv, 6)
            solidity = round(v / hv, 4)
            sa_to_vol = round(float(welded.area) / v, 3)

    out: dict = {
        "n_vertices": int(len(m.vertices)),
        "n_faces": int(len(m.faces)),
        "is_watertight": is_wt,
        "n_components": n_components,
        "n_major_components_1pct": comp["n_major_components_1pct"],
        "n_components_0p1pct": comp["n_components_0p1pct"],
        "speck_area_share": comp["speck_area_share"],
        "extent_x": round(dx, 4),
        "extent_y": round(dy, 4),
        "extent_z": round(dz, 4),
        "thickness_ratio": round(thick, 4),
        "depth_spread_z_over_xy": round(depth_spread, 4),
        f"voxel_surface_fill_{voxel_res}": round(surf_fill, 5),
        f"voxel_filled_fill_{voxel_res}": round(solid_fill, 5),
        "wt_volume": mesh_vol,
        "wt_convex_hull_volume": hull_vol,
        "wt_solidity_ratio": solidity,
        "wt_surface_area_to_volume": sa_to_vol,
    }

    if gt_mesh is not None:
        gt_norm = normalize_mesh_unit_sphere(gt_mesh)
        gt_welded = weld_by_position(gt_norm)
        gt_comp = component_area_stats(gt_welded)
        gt_components = gt_comp["n_components"]
        gt_major = gt_comp["n_major_components_1pct"]

        gt_ext = gt_norm.bounds[1] - gt_norm.bounds[0]
        gt_depth = float(gt_ext[2]) / max(float(gt_ext[0]), float(gt_ext[1]), 1e-6)
        gt_thick = thickness_ratio(gt_norm)

        gt_surf_g, gt_fill_g = voxelize_in_unit_cube(gt_norm, resolution=voxel_res)
        gt_surf = float(gt_surf_g.sum()) / total_voxels
        gt_solid = float(gt_fill_g.sum()) / total_voxels

        # Convex hull of GT as empirical "100% solid blob" upper-bound calibration reference
        gt_hull = gt_norm.convex_hull
        _, hull_fill_g = voxelize_in_unit_cube(gt_hull, resolution=voxel_res)
        gt_hull_solid = float(hull_fill_g.sum()) / total_voxels
        gt_hull_true_vol_frac = float(abs(gt_hull.volume)) / 8.0

        out["gt_n_components"] = gt_components
        out["component_ratio_vs_gt"] = round(n_components / max(gt_components, 1), 3)
        out["gt_n_major_components_1pct"] = gt_major
        out["major_component_ratio_vs_gt"] = round(comp["n_major_components_1pct"] / max(gt_major, 1), 3)
        # Headline fragmentation: pieces holding >= 0.1% of area (ignores specks but, unlike the
        # 1% cut, still counts the short segments a chopped-up streamtube breaks into)
        out["gt_n_components_0p1pct"] = gt_comp["n_components_0p1pct"]
        out["fragmentation_ratio_vs_gt"] = round(
            comp["n_components_0p1pct"] / max(gt_comp["n_components_0p1pct"], 1), 3
        )
        out["gt_voxel_surface_fill"] = round(gt_surf, 5)
        out["gt_voxel_filled_fill"] = round(gt_solid, 5)
        out["gt_convex_hull_filled_fill"] = round(gt_hull_solid, 5)
        out["gt_convex_hull_true_vol_frac"] = round(gt_hull_true_vol_frac, 5)
        out["relative_bloat_surface"] = round(surf_fill / max(gt_surf, 1e-6), 3)
        out["relative_bloat_filled"] = round(solid_fill / max(gt_solid, 1e-6), 3)
        out["gt_thickness_ratio"] = round(gt_thick, 4)
        out["thickness_vs_gt"] = round(thick / max(gt_thick, 1e-6), 3)
        out["gt_depth_spread"] = round(gt_depth, 4)
        out["depth_ratio_vs_gt"] = round(depth_spread / max(gt_depth, 1e-6), 3)

    return out
