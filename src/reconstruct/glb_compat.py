"""Make reconstructed .glb files readable by VTK's glTF importer.

Some generators (e.g. the TRELLIS.2 Space) write textures with the EXT_texture_webp extension and
mark it *required*. vtkGLTFImporter does not support it and aborts the whole import, which would
leave the evaluator rendering blank images. trimesh can decode WebP (via Pillow), so we re-export
the scene as a standard glTF 2.0 binary with PNG textures. Geometry is unchanged (verified on
conversion), and the untouched original is kept under <model>/raw/ for provenance.

Usage:
    uv run python -m src.reconstruct.glb_compat data/reconstructions/trellis2/*.glb
"""

from __future__ import annotations

import json
import shutil
import struct
import sys
from pathlib import Path

import numpy as np
import trimesh

VTK_UNSUPPORTED_REQUIRED = {"EXT_texture_webp"}


def required_extensions(glb_path: Path) -> set[str]:
    """Read extensionsRequired from a .glb's JSON chunk without loading the mesh."""
    data = Path(glb_path).read_bytes()
    if data[:4] != b"glTF":
        return set()
    json_len, chunk_type = struct.unpack_from("<II", data, 12)
    if chunk_type != 0x4E4F534A:  # 'JSON'
        return set()
    doc = json.loads(data[20 : 20 + json_len].decode("utf-8"))
    return set(doc.get("extensionsRequired", []))


def make_vtk_compatible(glb_path: Path) -> bool:
    """Convert in place if needed; returns True if the file was converted."""
    glb_path = Path(glb_path)
    blocking = required_extensions(glb_path) & VTK_UNSUPPORTED_REQUIRED
    if not blocking:
        return False

    raw_dir = glb_path.parent / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw_copy = raw_dir / glb_path.name
    if not raw_copy.exists():
        shutil.copy2(glb_path, raw_copy)

    before = trimesh.load(raw_copy, force="mesh")
    scene = trimesh.load(raw_copy)
    scene.export(glb_path, file_type="glb")

    after = trimesh.load(glb_path, force="mesh")
    if len(after.faces) != len(before.faces) or not np.allclose(after.bounds, before.bounds, atol=1e-5):
        shutil.copy2(raw_copy, glb_path)
        raise RuntimeError(f"Geometry changed while converting {glb_path}; original restored.")
    still_blocking = required_extensions(glb_path) & VTK_UNSUPPORTED_REQUIRED
    if still_blocking:
        raise RuntimeError(f"{glb_path} still requires {still_blocking} after conversion.")
    print(f"  [glb_compat] {glb_path}: removed required {sorted(blocking)} (PNG textures); original -> {raw_copy}")
    return True


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]]
    if not paths:
        raise SystemExit("usage: python -m src.reconstruct.glb_compat <file.glb> [...]")
    for p in paths:
        if not make_vtk_compatible(p):
            print(f"  [glb_compat] {p}: already VTK-compatible")


if __name__ == "__main__":
    main()
