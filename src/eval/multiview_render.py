"""Step 1.3: Matched-pipeline glTF rendering and unbiased split orientation alignment.

Key guarantees (from PLAN.md):
  1. Matched-pipeline rendering: gt.glb AND every reconstructed .glb (Tripo, Meshy, TRELLIS.2)
     are imported via the exact same VTK vtkGLTFImporter + studio lighting + canonical cameras,
     so an exact copy of gt.glb scores 1.000 with zero renderer confound.
  2. Synthetic alignment (alignment_mode = 'voxel_iou+front_tiebreak'):
     - Generators return meshes in their OWN canonical object frame, not the input camera's
       (TRELLIS.2 lays flat figures on the ground; Tripo stands them up facing +/-X), so the
       input view direction must be searched.
     - Search 6 view directions x in-plane roll every 15 deg (the 24 cube rotations x roll
       offsets), then pitch/yaw +/-15..45 deg and roll +/-3..6 deg around the top 3 picks by
       voxel IoU, by front score and by their sum.
     - Primary: 3D agreement with gt.glb, as dilated 32^3 voxel IoU (meshes re-normalized to the
       unit sphere in each candidate frame).
     - Orientations within 0.05 of the best voxel IoU (rotations voxels barely see, e.g. yaw on a
       near-symmetric vortex) are decided by registering the front view to the input: front
       score = mean of coarse coverage IoU and coarse (28x28) RGB layout correlation between the
       front render and the GT front render (which IS the input image), both cropped to their
       content box first (generators only reproduce the input up to 2D scale and position).
     - Why not front registration first (the Dec 8 pilot rule): a front view alone can be matched
       by the wrong pose. Hunyuan3D's vortex is taller than GT, and tilting it 45 deg toward the
       camera restored the input's silhouette (front 0.84 vs 0.61 upright) while voxel IoU fell
       to 0.28 (0.50 at the voxel-first pick).
     - Relief mode (alignment_mode = 'relief_face_on+front_registration'): if a reconstruction's
       thinnest principal extent is < 0.25x its middle one, it is a plate, which can only have
       been reconstructed facing the input camera; only face-on orientations (in-plane roll
       every 10 deg, refined to 2 deg, front or back face) are searched, ranked by front score
       with voxel IoU breaking ties. Here voxel IoU cannot lead: a flattened reconstruction has no
       orientation that matches a 3D GT, and voxel IoU then favours slabs tilted edge-on (pilot:
       every slab orientation of the arrow glyphs scored ~0.13, with 19-28 tied).
     - No DINOv2/SigLIP2 is used, so the perceptual scores are not what the alignment optimized.
  3. Real VIS30K alignment (alignment_mode = 'front_view_only_dinov2'):
     - Rank the 24 cube rotations + xyz fine sweep by DINOv2 front-view similarity to the
       aspect-padded paper figure (silhouettes alone can't tell a box's front from its back).
     - CLS is near-invariant to 180 deg flips, so the pick and its three 180 deg twins (yaw =
       mirrored back, roll = upside-down, both) are re-ranked by DINOv2 patch-token similarity;
       a top-2 gap < MIRROR_MARGIN is flagged for a manual look.
     - A manual per-case rotation in configs/alignment_overrides.json takes precedence
       (alignment_mode = 'manual_override'); the automatic pick is still computed and its
       angular distance to the override is logged so the auto path can be validated.
     - Because DINOv2 picks the orientation, `dinov2_front_vs_input` is selection-biased for
       auto-aligned figures; it is unbiased only under manual_override.
"""

from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import trimesh
import vtk
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.spatial.transform import Rotation
from vtkmodules.util import numpy_support

from src.eval.blob_metrics import (
    apply_rotation_3x3,
    normalize_mesh_unit_sphere,
    principal_box,
    voxelize_in_unit_cube,
)


def generate_24_cube_rotations() -> list[np.ndarray]:
    """Return all 24 proper right-angle rotation matrices (det == +1) in SO(3)."""
    rots: list[np.ndarray] = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((-1.0, 1.0), repeat=3):
            m = np.zeros((3, 3), dtype=np.float64)
            for row, (col, s) in enumerate(zip(perm, signs)):
                m[row, col] = s
            if np.linalg.det(m) > 0.5:
                rots.append(m)
    assert len(rots) == 24
    return rots


def yaw_rotation_matrix(deg: float) -> np.ndarray:
    """Rotation around world +Y axis by `deg` degrees."""
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


# Minimum patch-similarity gap between a pick and its 180 deg twin to trust the automatic
# front/back decision on real figures (pilot: asymmetric figure 0.082, near-symmetric 0.007).
MIRROR_MARGIN = 0.02


def rotation_angle_deg(rot_a: np.ndarray, rot_b: np.ndarray) -> float:
    """Geodesic angle (degrees) between two 3x3 rotation matrices."""
    rel = rot_a @ rot_b.T
    return float(np.rad2deg(np.arccos(np.clip((np.trace(rel) - 1.0) * 0.5, -1.0, 1.0))))


def axis_rotation_matrix(axis: str, deg: float) -> np.ndarray:
    """Rotation about world axis 'x' (pitch), 'y' (yaw) or 'z' (in-plane roll for the front camera)."""
    rad = np.deg2rad(deg)
    c, s = np.cos(rad), np.sin(rad)
    if axis == "x":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == "y":
        return yaw_rotation_matrix(deg)
    if axis == "z":
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    raise ValueError(f"Unknown axis {axis!r}")


def fine_rotations(base: np.ndarray, sweep_deg: list[float], axes: str = "xyz") -> list[np.ndarray]:
    """Off-grid refinements of a cube rotation: R_axis(deg) @ base for every axis and angle.

    Sweeping only yaw is not enough: a generator that lays a flat figure on the ground needs a
    pitch to face the camera, after which any residual misalignment is an in-plane roll.
    """
    return [axis_rotation_matrix(ax, float(d)) @ base for ax in axes for d in sweep_deg]


# A reconstruction is a relief (plate-like: two long sides, one thin) when its thinnest principal
# extent is < this fraction of its MIDDLE extent; it can only have been reconstructed facing the
# input camera. Thin/middle, not thin/long, so a long tube (pilot stents 0.57-0.99) is not a plate.
# Pilot: arrow-glyph reconstructions 0.08-0.20; every GT, vortex and stent >= 0.57.
RELIEF_THIN_TO_MIDDLE = 0.25

# Synthetic alignment: flag the pose for a manual look when the voxel-first pick's front score is
# this far below the best front score of any candidate (pilot: Hunyuan3D vortex 0.21, all other
# meshes <= 0.08).
SYN_FRONT_GAP_FLAG = 0.10


def relief_normal(mesh: trimesh.Trimesh) -> np.ndarray | None:
    """Unit normal of a plate-like mesh (its thinnest principal axis), or None if it is not flat."""
    axes, ext = principal_box(mesh)
    if ext[0] / max(ext[1], 1e-9) >= RELIEF_THIN_TO_MIDDLE:
        return None
    return axes[:, 0] / np.linalg.norm(axes[:, 0])


def face_on_rotations(normal: np.ndarray, roll_step_deg: float = 10.0) -> list[np.ndarray]:
    """Rotations that point `normal` (or its opposite, i.e. the back face) at the front camera
    (+z), each followed by every in-plane roll in `roll_step_deg` steps."""
    out: list[np.ndarray] = []
    for sign in (1.0, -1.0):
        to_cam = Rotation.align_vectors([[0.0, 0.0, 1.0]], [sign * normal])[0].as_matrix()
        out.extend(axis_rotation_matrix("z", float(d)) @ to_cam for d in np.arange(0.0, 360.0, roll_step_deg))
    return out


def _make_studio_ibl_equirect(width: int = 256, height: int = 128) -> vtk.vtkTexture:
    """Create a neutral, bright soft-box studio equirectangular IBL texture for VTK PBR rendering.

    Using a 2D equirectangular texture lets VTK compute spherical harmonics cleanly with zero
    warnings while giving gt.glb and all glTF PBR models identical studio illumination.
    """
    # Vertical gradient from floor (y=0, cool gray) -> horizon walls -> bright white overhead softbox (y=H-1)
    v = np.linspace(0.0, 1.0, height, dtype=np.float32)  # 0=bottom (-Y), 0.5=horizon, 1=top (+Y)
    floor_rgb = np.array([165.0, 172.0, 182.0], dtype=np.float32)
    wall_rgb = np.array([222.0, 226.0, 232.0], dtype=np.float32)
    ceil_rgb = np.array([255.0, 255.0, 255.0], dtype=np.float32)

    rows = np.empty((height, 3), dtype=np.float32)
    for y_idx, t in enumerate(v):
        if t < 0.5:
            a = t / 0.5
            rows[y_idx] = (1.0 - a) * floor_rgb + a * wall_rgb
        else:
            a = (t - 0.5) / 0.5
            rows[y_idx] = (1.0 - a) * wall_rgb + a * ceil_rgb

    arr = np.broadcast_to(np.round(rows)[:, None, :].astype(np.uint8), (height, width, 3)).copy()
    img = vtk.vtkImageData()
    img.SetDimensions(width, height, 1)
    vtk_arr = numpy_support.numpy_to_vtk(arr.reshape(-1, 3), deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    vtk_arr.SetNumberOfComponents(3)
    img.GetPointData().SetScalars(vtk_arr)

    tex = vtk.vtkTexture()
    tex.SetInputData(img)
    tex.SetColorModeToDirectScalars()
    tex.MipmapOn()
    tex.InterpolateOn()
    return tex


class GLBSceneRenderer:
    """Reusable offscreen VTK glTF renderer for a single .glb file."""

    def __init__(self, glb_path: Path, size: tuple[int, int] = (512, 512), camera_distance: float = 3.2) -> None:
        self.glb_path = Path(glb_path)
        self.size = size
        self.camera_distance = camera_distance

        # Keep raw vertices: normalization (bbox center + max radius) is recomputed AFTER each rotation
        # so it matches blob_metrics.normalize_mesh_unit_sphere(rotated mesh) 1:1 for any rotation.
        tm = trimesh.load(self.glb_path, force="mesh")
        self._pts = np.asarray(tm.vertices, dtype=np.float64)

        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(1.0, 1.0, 1.0)  # Clean white studio background

        self.window = vtk.vtkRenderWindow()
        self.window.SetOffScreenRendering(1)
        self.window.SetMultiSamples(4)
        self.window.AddRenderer(self.renderer)
        self.window.SetSize(size[0], size[1])

        importer = vtk.vtkGLTFImporter()
        importer.SetFileName(str(self.glb_path))
        importer.SetRenderWindow(self.window)
        importer.Update()
        self._importer = importer

        # Collect imported actors and unify onto PBR so gt.glb and all glTF models share identical shading
        self.actors: list[vtk.vtkActor] = []
        col = self.renderer.GetActors()
        col.InitTraversal()
        for _ in range(col.GetNumberOfItems()):
            act = col.GetNextActor()
            prop = act.GetProperty()
            if prop.GetInterpolation() != vtk.VTK_PBR:
                prop.SetInterpolationToPBR()
                prop.SetMetallic(0.05)
                prop.SetRoughness(0.45)
            self.actors.append(act)

        # vtkGLTFImporter logs import failures (e.g. an unsupported required extension such as
        # EXT_texture_webp) but does not raise, which silently yields blank white renders and
        # meaningless ~0.05 perceptual scores. Fail loudly instead.
        if not self.actors:
            raise RuntimeError(
                f"VTK imported no geometry from {self.glb_path}. If the log mentions an unsupported "
                "glTF extension (e.g. EXT_texture_webp), convert it with "
                "`uv run python -m src.reconstruct.glb_compat <file>`."
            )

        # Attach neutral studio equirectangular IBL + balanced studio key/fill/rim lights for ALL models
        self._env_tex = _make_studio_ibl_equirect()
        self.renderer.UseImageBasedLightingOn()
        self.renderer.SetEnvironmentTexture(self._env_tex)
        self.renderer.SetEnvironmentUp(0.0, 1.0, 0.0)
        self.renderer.SetEnvironmentRight(1.0, 0.0, 0.0)

        self.renderer.RemoveAllLights()
        for pos, intensity in [
            ((2.5, 3.0, 4.0), 1.40),
            ((-3.0, 1.0, 3.0), 0.90),
            ((0.0, 2.5, -4.0), 0.80),
        ]:
            light = vtk.vtkLight()
            light.SetPosition(*pos)
            light.SetFocalPoint(0.0, 0.0, 0.0)
            light.SetIntensity(intensity)
            self.renderer.AddLight(light)

        self.set_rotation(np.eye(3, dtype=np.float64))

    def set_rotation(self, rot_3x3: np.ndarray) -> None:
        """Rotate by R, then center on the ROTATED axis-aligned bbox and scale to the unit sphere.

        Normalizing after rotation matters for off-grid rotations (e.g. a 30 deg yaw): the
        axis-aligned bbox of a rotated mesh is not the rotated bbox, so normalizing first would
        shift and rescale the object in frame and penalize perceptual scores for framing alone.
        """
        rpts = self._pts @ rot_3x3.T
        center = 0.5 * (rpts.min(axis=0) + rpts.max(axis=0))
        max_radius = max(float(np.linalg.norm(rpts - center, axis=1).max()), 1e-6)
        scale = 1.0 / max_radius
        m4 = np.eye(4, dtype=np.float64)
        m4[:3, :3] = rot_3x3 * scale
        m4[:3, 3] = -center * scale

        vtk_mat = vtk.vtkMatrix4x4()
        for r in range(4):
            for c in range(4):
                vtk_mat.SetElement(r, c, float(m4[r, c]))

        tf = vtk.vtkTransform()
        tf.SetMatrix(vtk_mat)
        for act in self.actors:
            act.SetUserTransform(tf)

    def render_view(self, azimuth: float, elevation: float, size: tuple[int, int] | None = None) -> Image.Image:
        if size is not None and size != self.size:
            self.window.SetSize(size[0], size[1])
            self.size = size

        cam = self.renderer.GetActiveCamera()
        cam.SetFocalPoint(0.0, 0.0, 0.0)
        cam.SetPosition(0.0, 0.0, self.camera_distance)
        cam.SetViewUp(0.0, 1.0, 0.0)
        cam.SetViewAngle(35.0)
        cam.Azimuth(azimuth)
        cam.Elevation(elevation)
        cam.OrthogonalizeViewUp()
        self.renderer.ResetCameraClippingRange()

        self.window.Render()

        w2if = vtk.vtkWindowToImageFilter()
        w2if.SetInput(self.window)
        w2if.ReadFrontBufferOff()
        w2if.Update()

        img = w2if.GetOutput()
        dims = img.GetDimensions()
        arr = numpy_support.vtk_to_numpy(img.GetPointData().GetScalars())
        arr = arr.reshape(dims[1], dims[0], -1)
        # VTK origin is bottom-left; flip vertically for standard top-left PIL orientation
        arr = np.flipud(arr)[:, :, :3].copy()
        return Image.fromarray(arr, mode="RGB")

    def render_depth(self, azimuth: float, elevation: float, size: tuple[int, int] | None = None) -> np.ndarray:
        """Per-pixel distance along the view axis (normalized-mesh units) for the same camera as
        `render_view`; NaN on background. Used by the Step 1.4 depth-order task probe."""
        self.render_view(azimuth, elevation, size=size)
        w2if = vtk.vtkWindowToImageFilter()
        w2if.SetInput(self.window)
        w2if.SetInputBufferTypeToZBuffer()
        w2if.ReadFrontBufferOff()
        w2if.Update()
        img = w2if.GetOutput()
        dims = img.GetDimensions()
        z = numpy_support.vtk_to_numpy(img.GetPointData().GetScalars()).reshape(dims[1], dims[0]).astype(np.float64)
        z = np.flipud(z)
        near, far = self.renderer.GetActiveCamera().GetClippingRange()
        # OpenGL perspective depth in [0, 1] -> eye-space distance
        ndc = 2.0 * z - 1.0
        dist = 2.0 * near * far / (far + near - ndc * (far - near))
        dist[z >= 1.0 - 1e-7] = np.nan
        return dist

    def render_canonical_views(
        self,
        views: list[dict],
        rot_3x3: np.ndarray | None = None,
        size: tuple[int, int] | None = None,
    ) -> dict[str, Image.Image]:
        if rot_3x3 is not None:
            self.set_rotation(rot_3x3)
        out: dict[str, Image.Image] = {}
        for v in views:
            out[v["name"]] = self.render_view(float(v["azimuth"]), float(v["elevation"]), size=size)
        return out


def extract_silhouette_mask(img: Image.Image, bg_tol: int = 18) -> np.ndarray:
    """Extract foreground binary mask by flood-filling from image borders matching corner bg color."""
    arr = np.asarray(img.convert("RGB"), dtype=np.int16)
    h, w, _ = arr.shape
    corners = np.array([arr[0, 0], arr[0, w - 1], arr[h - 1, 0], arr[h - 1, w - 1]])
    bg_color = np.median(corners, axis=0)
    is_bg_candidate = np.max(np.abs(arr - bg_color[None, None, :]), axis=2) <= bg_tol

    # Keep only background pixels connected to the outer border (preserves interior white gaps/highlights)
    labeled, _ = ndimage.label(is_bg_candidate)
    border_labels = set(
        np.concatenate([labeled[0, :], labeled[-1, :], labeled[:, 0], labeled[:, -1]]).tolist()
    )
    border_labels.discard(0)
    bg_mask = np.isin(labeled, list(border_labels))
    return ~bg_mask


def mask_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    inter = int(np.logical_and(mask_a, mask_b).sum())
    union = int(np.logical_or(mask_a, mask_b).sum())
    return float(inter) / float(union) if union > 0 else 0.0


def coverage_iou(mask_a: np.ndarray, mask_b: np.ndarray, block: int = 8) -> float:
    """IoU of coarse occupancy grids (a cell is on if any pixel in its block x block tile is).

    Pixel IoU of thin glyphs and tubes collapses to ~0.1 under small offsets, which makes it
    noise; coarse coverage compares where the figure's content lies in the frame.
    """
    def pool(m: np.ndarray) -> np.ndarray:
        h, w = (m.shape[0] // block) * block, (m.shape[1] // block) * block
        return m[:h, :w].reshape(h // block, block, w // block, block).any(axis=(1, 3))

    return mask_iou(pool(mask_a), pool(mask_b))


def foreground_rgb_corr(img_a: Image.Image, img_b: Image.Image) -> float:
    """Normalized RGB correlation on union foreground pixels (breaks 0-vs-180 color/mirror ties)."""
    a_im = img_a.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    b_im = img_b.convert("RGB").resize((128, 128), Image.Resampling.BILINEAR)
    fg = np.logical_or(extract_silhouette_mask(a_im), extract_silhouette_mask(b_im))
    if int(fg.sum()) < 20:
        fg = np.ones((128, 128), dtype=bool)
    a = np.asarray(a_im, dtype=np.float32)[fg].ravel()
    b = np.asarray(b_im, dtype=np.float32)[fg].ravel()
    a -= a.mean()
    b -= b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-6 else 0.0


def frame_to_content(img: Image.Image, size: tuple[int, int] = (224, 224), margin: float = 0.04) -> Image.Image:
    """Crop to the foreground bounding box and pad back to `size` (aspect preserved, white).

    Image-to-3D output only reproduces the input up to 2D scale and position, and our renders are
    normalized in 3D (unit sphere), so a flattened slab and a thick GT cloud land at different 2D
    scales. Comparing content-framed images removes that confound; otherwise tilting a slab
    (which squashes its projection) can score better than facing the camera.
    """
    mask = extract_silhouette_mask(img)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return img.resize(size, Image.Resampling.BILINEAR)
    pad = int(round(margin * max(xs.max() - xs.min(), ys.max() - ys.min())))
    box = (
        max(int(xs.min()) - pad, 0),
        max(int(ys.min()) - pad, 0),
        min(int(xs.max()) + pad + 1, img.width),
        min(int(ys.max()) + pad + 1, img.height),
    )
    return ImageOps.pad(img.convert("RGB").crop(box), size, method=Image.Resampling.BILINEAR, color=(255, 255, 255))


def coarse_rgb_corr(img_a: Image.Image, img_b: Image.Image, size: int = 28) -> float:
    """Pearson correlation of box-downsampled RGB images: compares colour LAYOUT (e.g. red source
    left, blue sink right), which is invariant to thin-glyph pixel offsets but not to in-plane
    rotation or mirroring."""
    a = np.asarray(img_a.convert("RGB").resize((size, size), Image.Resampling.BOX), dtype=np.float32).ravel()
    b = np.asarray(img_b.convert("RGB").resize((size, size), Image.Resampling.BOX), dtype=np.float32).ravel()
    a -= a.mean()
    b -= b.mean()
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-6 else 0.0


def _voxel_iou_dilated(grid_a: np.ndarray, grid_b: np.ndarray) -> float:
    inter = int(np.logical_and(grid_a, grid_b).sum())
    union = int(np.logical_or(grid_a, grid_b).sum())
    return float(inter) / float(union) if union > 0 else 0.0


def align_synthetic_mesh(
    recon_glb: Path,
    gt_glb: Path,
    views: list[dict],
    gt_views_lowres: dict[str, Image.Image],
    voxel_res: int = 32,
    dilation_cells: int = 1,
    tie_tol: float = 0.05,
    fine_sweep: list[float] | None = None,
    align_size: tuple[int, int] = (224, 224),
    n_sweep_bases: int = 3,
    override_rot: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Synthetic alignment against gt.glb.

    Volumetric meshes: dilated 32^3 voxel IoU vs gt.glb decides; orientations within `tie_tol`
    of the best voxel IoU (e.g. yaw on a near-symmetric vortex) are decided by front-view
    registration to the input (coverage + coarse colour layout).
    Reliefs (plate-like meshes): face-on orientations only, ranked by front registration, with
    voxel IoU breaking front-score ties within `tie_tol`.
    If the pick's front score is more than SYN_FRONT_GAP_FLAG below the best front score of any
    candidate, the two criteria disagree (the mesh's shape differs from GT, so each has its own
    best fit) and the pose is flagged for a manual look. `override_rot` (from
    configs/alignment_overrides.json) then replaces the pick; the automatic pick is still computed
    and its angle to the override is logged.
    """
    fine_sweep = fine_sweep or [-45, -30, -15, 15, 30, 45]
    gt_mesh = normalize_mesh_unit_sphere(trimesh.load(gt_glb, force="mesh"))
    rec_mesh = normalize_mesh_unit_sphere(trimesh.load(recon_glb, force="mesh"))

    # Precompute GT dilated voxel grid + sample recon surface once for ultra-fast rotation scoring
    gt_surf, _ = voxelize_in_unit_cube(gt_mesh, resolution=voxel_res, min_samples=25000, max_samples=60000)
    gt_dil = ndimage.binary_dilation(gt_surf, iterations=dilation_cells) if dilation_cells > 0 else gt_surf

    rec_pts, _ = trimesh.sample.sample_surface(rec_mesh, 35000, seed=42)
    rec_verts = np.asarray(rec_mesh.vertices, dtype=np.float64)

    def score_rot_voxel(rot: np.ndarray) -> float:
        # Re-normalize in the rotated frame (same convention as normalize_mesh_unit_sphere)
        rv = rec_verts @ rot.T
        c = 0.5 * (rv.min(axis=0) + rv.max(axis=0))
        r = max(float(np.linalg.norm(rv - c, axis=1).max()), 1e-6)
        rpts = (rec_pts @ rot.T - c) / r
        coords = np.clip(np.floor((rpts + 1.0) * 0.5 * voxel_res).astype(np.int32), 0, voxel_res - 1)
        g = np.zeros((voxel_res, voxel_res, voxel_res), dtype=bool)
        g[coords[:, 0], coords[:, 1], coords[:, 2]] = True
        if dilation_cells > 0:
            g = ndimage.binary_dilation(g, iterations=dilation_cells)
        return _voxel_iou_dilated(g, gt_dil)

    gt_front = frame_to_content(gt_views_lowres["front_0"], align_size)
    gt_front_mask = extract_silhouette_mask(gt_front)
    renderer = GLBSceneRenderer(recon_glb, size=align_size)

    # Candidate record: (front, coverage, colour, voxel IoU, rotation)
    scored: dict[tuple, tuple[float, float, float, float, np.ndarray]] = {}

    def add(rots: list[np.ndarray]) -> None:
        for rot in rots:
            key = tuple(np.round(rot, 4).ravel())
            if key in scored:
                continue
            renderer.set_rotation(rot)
            front = frame_to_content(renderer.render_view(0.0, 0.0, size=align_size), align_size)
            cov = coverage_iou(extract_silhouette_mask(front), gt_front_mask)
            col = max(coarse_rgb_corr(front, gt_front), 0.0)
            scored[key] = (0.5 * (cov + col), cov, col, score_rot_voxel(rot), rot)

    def top(key_fn, n: int = n_sweep_bases) -> list[tuple]:
        return sorted(scored.values(), key=key_fn, reverse=True)[:n]

    normal = relief_normal(rec_mesh)
    if normal is not None:
        # Relief: only face-on orientations are physically possible; search roll + front/back flip.
        # (Voxel IoU against a 3D GT would otherwise reward tilting the slab edge-on.)
        add(face_on_rotations(normal))
        # Thin glyphs make the front score sharp in roll: refine +/-2..8 deg around the best picks
        for item in top(lambda x: x[0]):
            add(fine_rotations(item[4], [-8, -6, -4, -2, 2, 4, 6, 8], axes="z"))
        primary, secondary = 0, 3  # front registration first, voxel IoU breaks ties
        mode = "relief_face_on+front_registration"
    else:
        # Stage 1: 6 view directions x in-plane roll every 15 deg (24 cube rotations x roll offsets).
        # Roll changes the front view the most, so it is searched exhaustively: with cube rotations
        # alone, a 30 deg roll scramble pushed the true base out of the refinement pool (self-test).
        offsets = (15, 30, 45, 60, 75)

        def refine() -> None:
            # Stage 2: off-grid pitch/yaw, then Stage 3: fine roll, around the top picks by voxel IoU,
            # by front score, and by their sum (the two criteria peak in different places on a poor mesh)
            for axes, sweep in (("xy", fine_sweep), ("z", [-6, -3, 3, 6])):
                bases = top(lambda x: x[3]) + top(lambda x: x[0]) + top(lambda x: x[0] + x[3])
                for item in bases:
                    add(fine_rotations(item[4], sweep, axes=axes))

        add([axis_rotation_matrix("z", d) @ c for c in generate_24_cube_rotations() for d in (0, *offsets)])
        refine()
        # Stage 1b: the same offsets about x and y, refined again. With roll offsets only, a 30 deg yaw
        # scramble failed the self-test on a near-cubic glyph lattice (syn_vortex_cone_glyphs) and on a
        # 2-fold spiral (syn_spiral_saddle): their twin 90 / 180 deg away lies on the roll grid, scores
        # high and fills the refinement pool, while the true base, 30 deg off the grid, ranks ~13th.
        # Run after the roll pass, so every roll-pass candidate is still scored: the best voxel IoU can
        # only rise.
        add([axis_rotation_matrix(ax, d) @ c for c in generate_24_cube_rotations() for ax in "xy" for d in offsets])
        refine()
        primary, secondary = 3, 0  # voxel IoU first, front registration breaks ties
        mode = "voxel_iou+front_tiebreak"

    cands = list(scored.values())
    best_primary = max(c[primary] for c in cands)
    tied = [c for c in cands if c[primary] >= best_primary - tie_tol]
    f_score, f_cov, f_col, best_vox, best_rot = max(tied, key=lambda c: c[secondary])
    best_front_any = max(c[0] for c in cands)
    front_gap = best_front_any - f_score

    auto_vs_override = None
    if override_rot is not None:
        auto_vs_override = round(rotation_angle_deg(best_rot, override_rot), 1)
        add([override_rot])
        f_score, f_cov, f_col, best_vox, best_rot = scored[tuple(np.round(override_rot, 4).ravel())]
        mode = f"manual_override (auto: {mode})"

    info = {
        "alignment_mode": mode,
        "front_score": round(float(f_score), 4),
        "front_coverage_iou": round(float(f_cov), 4),
        "front_coarse_rgb_corr": round(float(f_col), 4),
        "n_ties": int(len(tied)),
        "best_dilated_voxel_iou": round(float(best_vox), 4),
        "best_front_score_any_pose": round(float(best_front_any), 4),
        "auto_front_gap": round(float(front_gap), 4),
        "pose_ambiguous_check_manually": bool(front_gap > SYN_FRONT_GAP_FLAG),
        "auto_vs_override_deg": auto_vs_override,
        "align_rot_euler_xyz_deg": " ".join(
            f"{a:.1f}" for a in Rotation.from_matrix(best_rot).as_euler("xyz", degrees=True)
        ),
    }
    return best_rot, info


def align_real_figure_mesh(
    recon_glb: Path,
    input_png: Path,
    dino_embed_fn=None,
    dino_patch_fn=None,
    override_rot: np.ndarray | None = None,
    tie_tol: float = 0.02,
    fine_sweep: list[float] | None = None,
    align_size: tuple[int, int] = (224, 224),
) -> tuple[np.ndarray, dict]:
    """Front-view alignment for real VIS30K figures using DINOv2 over 24 rotations + xyz fine sweep.

    Using DINOv2 here is clean because real figures have no GT novel views (no front-to-novel
    drop is reported) and silhouette-only alignment gets fooled by symmetric blank walls/backs.
    Supports an optional manual override_rot from configs/alignment_overrides.json. The
    automatic pick is always computed so its distance to the override validates the auto path.
    """
    auto_rot, auto_info = _auto_align_real_figure(
        recon_glb,
        input_png,
        dino_embed_fn=dino_embed_fn,
        dino_patch_fn=dino_patch_fn,
        tie_tol=tie_tol,
        fine_sweep=fine_sweep,
        align_size=align_size,
    )
    if override_rot is None:
        return auto_rot, {**auto_info, "auto_vs_override_deg": None}
    return override_rot, {
        **{k: v for k, v in auto_info.items() if k != "alignment_mode"},
        "alignment_mode": "manual_override",
        "auto_alignment_mode": auto_info["alignment_mode"],
        "auto_vs_override_deg": round(rotation_angle_deg(auto_rot, override_rot), 1),
    }


def _auto_align_real_figure(
    recon_glb: Path,
    input_png: Path,
    dino_embed_fn=None,
    dino_patch_fn=None,
    tie_tol: float = 0.02,
    fine_sweep: list[float] | None = None,
    align_size: tuple[int, int] = (224, 224),
) -> tuple[np.ndarray, dict]:
    """Automatic front-view alignment (DINOv2 ranking, or silhouette IoU fallback)."""
    fine_sweep = fine_sweep or [-45, -30, -15, 15, 30, 45]
    with Image.open(input_png) as im:
        rgb_raw = im.convert("RGB")
        # Preserve aspect ratio with border-color padding so wide figures don't squash into squares!
        arr_raw = np.asarray(rgb_raw, dtype=np.int16)
        h0, w0, _ = arr_raw.shape
        corners = np.array([arr_raw[0, 0], arr_raw[0, w0 - 1], arr_raw[h0 - 1, 0], arr_raw[h0 - 1, w0 - 1]])
        bg_rgb = tuple(int(c) for c in np.median(corners, axis=0))
        target_img = ImageOps.pad(rgb_raw, align_size, method=Image.Resampling.BILINEAR, color=bg_rgb)
    target_mask = extract_silhouette_mask(target_img)

    renderer = GLBSceneRenderer(recon_glb, size=align_size)
    base_rots = generate_24_cube_rotations()

    base_imgs: list[Image.Image] = []
    base_sil_ious: list[float] = []
    for r in base_rots:
        renderer.set_rotation(r)
        front_im = renderer.render_view(0.0, 0.0, size=align_size)
        base_imgs.append(front_im)
        base_sil_ious.append(mask_iou(extract_silhouette_mask(front_im), target_mask))

    if dino_embed_fn is not None:
        # Score all 24 cube rotations in one fast batched DINOv2 GPU pass
        t_feat = dino_embed_fn([target_img])[0]
        b_feats = dino_embed_fn(base_imgs)
        b_scores = (b_feats @ t_feat).tolist()
        ranked_24 = sorted(
            zip(b_scores, base_sil_ious, base_rots), key=lambda x: x[0], reverse=True
        )
        # Fine x/y/z sweep around top 3 DINOv2 cube orientations
        sweep_rots: list[np.ndarray] = []
        sweep_imgs: list[Image.Image] = []
        sweep_sil_ious: list[float] = []
        for _, _, base_r in ranked_24[:3]:
            for r_yaw in fine_rotations(base_r, fine_sweep):
                renderer.set_rotation(r_yaw)
                fim = renderer.render_view(0.0, 0.0, size=align_size)
                sweep_rots.append(r_yaw)
                sweep_imgs.append(fim)
                sweep_sil_ious.append(mask_iou(extract_silhouette_mask(fim), target_mask))

        s_feats = dino_embed_fn(sweep_imgs)
        s_scores = (s_feats @ t_feat).tolist()
        all_candidates = list(ranked_24) + list(zip(s_scores, sweep_sil_ious, sweep_rots))
        all_candidates.sort(key=lambda x: x[0], reverse=True)

        best_score, best_sil, best_rot = all_candidates[0]

        # DINOv2's global CLS embedding is near-invariant to 180 deg flips of a figure-like slab:
        # it is trained with random horizontal flips, so it cannot tell front from back (a 180 deg
        # yaw shows the same picture mirrored), and it barely separates upright from upside-down
        # (Hunyuan3D's 2009 flow loops: CLS 0.714 upside-down vs 0.695 upright). Decide among the
        # pick and its three 180 deg twins (yaw, roll, yaw+roll) with position-aware patch-token
        # similarity, which mirroring and turning upside-down both change.
        flip_used = "none"
        patch_scores: dict[str, float] | None = None
        if dino_patch_fn is not None:
            twins = {
                "none": best_rot,
                "yaw180": yaw_rotation_matrix(180.0) @ best_rot,
                "roll180": axis_rotation_matrix("z", 180.0) @ best_rot,
                "yaw180+roll180": axis_rotation_matrix("z", 180.0) @ yaw_rotation_matrix(180.0) @ best_rot,
            }
            twin_ims = []
            for rot in twins.values():
                renderer.set_rotation(rot)
                twin_ims.append(renderer.render_view(0.0, 0.0, size=align_size))
            feats = dino_patch_fn([target_img, *twin_ims])
            t_patch = feats[0]
            patch_scores = {
                name: float(np.mean(np.sum(f * t_patch, axis=-1))) for name, f in zip(twins, feats[1:])
            }
            flip_used = max(patch_scores, key=patch_scores.get)
            best_rot = twins[flip_used]

        # Near-symmetric figures give near-equal patch scores: the flip is genuinely ambiguous
        # from one image, so flag it for a manual look instead of trusting a coin flip.
        mirror_ambiguous = False
        if patch_scores is not None:
            top2 = sorted(patch_scores.values(), reverse=True)[:2]
            mirror_ambiguous = (top2[0] - top2[1]) < MIRROR_MARGIN
        return best_rot, {
            "alignment_mode": "front_view_only_dinov2",
            "best_front_align_score": round(float(best_score), 4),
            "best_front_silhouette_iou": round(float(best_sil), 4),
            "flip_twin_used": flip_used,
            "mirror_ambiguous_check_manually": bool(mirror_ambiguous),
            "patch_sim_twins": (
                " ".join(f"{k}={v:.4f}" for k, v in patch_scores.items()) if patch_scores is not None else None
            ),
        }

    # Fallback if called without DINOv2: silhouette IoU + foreground RGB tie-break
    scored = list(zip(base_sil_ious, base_rots, base_imgs))
    scored.sort(key=lambda x: x[0], reverse=True)
    for _, base_r, _ in scored[:2]:
        for r_yaw in fine_rotations(base_r, fine_sweep):
            renderer.set_rotation(r_yaw)
            fim = renderer.render_view(0.0, 0.0, size=align_size)
            scored.append((mask_iou(extract_silhouette_mask(fim), target_mask), r_yaw, fim))
    scored.sort(key=lambda x: x[0], reverse=True)
    best_iou = scored[0][0]
    tied = [item for item in scored if item[0] >= best_iou - tie_tol]
    if len(tied) > 1:
        tied.sort(key=lambda item: foreground_rgb_corr(item[2], target_img), reverse=True)
    return tied[0][1], {
        "alignment_mode": "front_view_only_silhouette",
        "best_front_align_score": round(float(best_iou), 4),
        "best_front_silhouette_iou": round(float(best_iou), 4),
    }
