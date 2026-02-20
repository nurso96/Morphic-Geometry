"""Binary STL exporter — pure Python, no external dependencies.

Writes triangle meshes to binary STL format with computed face normals.
Binary format is used exclusively for file size efficiency (roughly
1/5 the size of ASCII STL for the same geometry).

Binary STL format:
    80 bytes  — header (arbitrary text)
    4 bytes   — uint32 triangle count
    Per triangle (50 bytes each):
        12 bytes — float32 normal (nx, ny, nz)
        12 bytes — float32 vertex 0 (x, y, z)
        12 bytes — float32 vertex 1 (x, y, z)
        12 bytes — float32 vertex 2 (x, y, z)
        2 bytes  — uint16 attribute byte count (unused, set to 0)
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Any

import numpy as np

from morphic.collapse.mesh import compute_face_normal


def export_stl(
    mesh: dict[str, Any],
    path: str | Path,
    solid_name: str = "morphic",
) -> Path:
    """Export a triangle mesh to binary STL file.

    Computes face normals from vertex winding order (CCW = outward).
    Writes binary format for compact file size.

    Args:
        mesh: Standard mesh dict with 'vertices' (V,3) and 'faces' (F,3).
        path: Output file path. Parent directories are created if needed.
        solid_name: Name embedded in the STL header.

    Returns:
        Path to the written file.

    Raises:
        ValueError: If mesh has no faces.
    """
    vertices = mesh["vertices"]
    faces = mesh["faces"]

    if len(faces) == 0:
        raise ValueError("Cannot export empty mesh to STL")

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    n_triangles = len(faces)

    with open(path, "wb") as f:
        # Header: 80 bytes, padded with zeros
        header = f"morphic-stl: {solid_name}".encode("ascii")[:80]
        header = header.ljust(80, b"\0")
        f.write(header)

        # Triangle count
        f.write(struct.pack("<I", n_triangles))

        # Write each triangle
        for face in faces:
            v0 = vertices[face[0]]
            v1 = vertices[face[1]]
            v2 = vertices[face[2]]

            normal = compute_face_normal(v0, v1, v2)

            # Normal (3 x float32)
            f.write(struct.pack("<3f", *normal.astype(np.float32)))
            # Vertex 0 (3 x float32)
            f.write(struct.pack("<3f", *v0.astype(np.float32)))
            # Vertex 1 (3 x float32)
            f.write(struct.pack("<3f", *v1.astype(np.float32)))
            # Vertex 2 (3 x float32)
            f.write(struct.pack("<3f", *v2.astype(np.float32)))
            # Attribute byte count (unused)
            f.write(struct.pack("<H", 0))

    return path


def read_stl_header(path: str | Path) -> dict[str, Any]:
    """Read metadata from a binary STL file without loading geometry.

    Args:
        path: Path to the STL file.

    Returns:
        Dict with 'header' (str), 'triangle_count' (int), 'file_size' (int).
    """
    path = Path(path)
    file_size = path.stat().st_size

    with open(path, "rb") as f:
        header_bytes = f.read(80)
        header = header_bytes.rstrip(b"\0").decode("ascii", errors="replace")
        count_bytes = f.read(4)
        triangle_count = struct.unpack("<I", count_bytes)[0]

    return {
        "header": header,
        "triangle_count": triangle_count,
        "file_size": file_size,
    }
