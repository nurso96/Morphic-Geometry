"""Mesh utilities — cleaning, analysis, and optimization.

Post-collapse utilities that operate on the standard mesh dict format.
These are pure functions that never modify the input mesh — they return
new mesh dicts with the requested transformations applied.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_face_normal(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Compute the unit normal of a triangle from its three vertices.

    Uses the cross product of two edges (CCW winding = outward normal).
    Returns a zero vector for degenerate triangles (zero-area).

    Args:
        v0, v1, v2: Triangle vertex positions (3,) each.

    Returns:
        Unit normal vector (3,), or zero vector if degenerate.
    """
    e1 = v1 - v0
    e2 = v2 - v0
    normal = np.cross(e1, e2)
    length = np.linalg.norm(normal)
    if length < 1e-12:
        return np.zeros(3, dtype=np.float64)
    return normal / length


def remove_degenerate_faces(
    vertices: np.ndarray,
    faces: np.ndarray,
    area_threshold: float = 1e-10,
) -> dict[str, Any]:
    """Remove triangles with zero or near-zero area.

    A degenerate triangle has two or more coincident vertices, or all
    three vertices are collinear. These produce rendering artifacts and
    invalid STL output.

    Args:
        vertices: Mesh vertices (V, 3).
        faces: Mesh face indices (F, 3).
        area_threshold: Triangles with area below this are removed.

    Returns:
        Cleaned mesh dict (vertices unchanged, degenerate faces removed).
    """
    if len(faces) == 0:
        return {"vertices": vertices, "faces": faces}

    keep = []
    for i, face in enumerate(faces):
        v0 = vertices[face[0]]
        v1 = vertices[face[1]]
        v2 = vertices[face[2]]
        # Area = 0.5 * |cross(e1, e2)|
        e1 = v1 - v0
        e2 = v2 - v0
        area = 0.5 * np.linalg.norm(np.cross(e1, e2))
        if area > area_threshold:
            keep.append(i)

    cleaned_faces = faces[keep] if keep else np.empty((0, 3), dtype=np.int64)
    return {"vertices": vertices, "faces": cleaned_faces}


def compute_bounding_box(vertices: np.ndarray) -> dict[str, np.ndarray]:
    """Compute the axis-aligned bounding box of a vertex set.

    Args:
        vertices: Mesh vertices (V, 3).

    Returns:
        Dict with 'min' (3,), 'max' (3,), and 'size' (3,) arrays.

    Raises:
        ValueError: If vertices array is empty.
    """
    if len(vertices) == 0:
        raise ValueError("Cannot compute bounding box of empty vertex set")

    vmin = vertices.min(axis=0)
    vmax = vertices.max(axis=0)
    return {
        "min": vmin,
        "max": vmax,
        "size": vmax - vmin,
    }


def optimize_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> dict[str, Any]:
    """Remove unreferenced vertices and compact index space.

    After boolean operations, many vertices may no longer be referenced
    by any face. This removes them and remaps face indices to a
    contiguous range.

    Args:
        vertices: Mesh vertices (V, 3).
        faces: Mesh face indices (F, 3).

    Returns:
        Optimized mesh dict with compacted vertices and remapped faces.
    """
    if len(faces) == 0:
        return {
            "vertices": np.empty((0, 3), dtype=np.float64),
            "faces": np.empty((0, 3), dtype=np.int64),
        }

    # Find which vertices are actually used
    used = np.unique(faces.ravel())
    n_used = len(used)

    # Build remap table: old index -> new index
    remap = np.full(len(vertices), -1, dtype=np.int64)
    remap[used] = np.arange(n_used, dtype=np.int64)

    new_vertices = vertices[used]
    new_faces = remap[faces]

    return {"vertices": new_vertices, "faces": new_faces}


def mesh_stats(
    vertices: np.ndarray,
    faces: np.ndarray,
) -> dict[str, Any]:
    """Compute summary statistics for a triangle mesh.

    Useful for validation and debugging. Reports vertex/face counts,
    bounding box dimensions, and total surface area.

    Args:
        vertices: Mesh vertices (V, 3).
        faces: Mesh face indices (F, 3).

    Returns:
        Dict with vertex_count, face_count, bbox, and total_area.
    """
    stats: dict[str, Any] = {
        "vertex_count": len(vertices),
        "face_count": len(faces),
    }

    if len(vertices) > 0:
        stats["bbox"] = compute_bounding_box(vertices)
    else:
        stats["bbox"] = None

    # Total surface area
    total_area = 0.0
    for face in faces:
        v0 = vertices[face[0]]
        v1 = vertices[face[1]]
        v2 = vertices[face[2]]
        e1 = v1 - v0
        e2 = v2 - v0
        total_area += 0.5 * np.linalg.norm(np.cross(e1, e2))
    stats["total_area"] = total_area

    return stats
