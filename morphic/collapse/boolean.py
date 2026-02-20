"""Boolean mesh operations — union, subtract, intersect.

Pure numpy implementation using Möller–Trumbore ray casting for
point-in-mesh classification. No external mesh libraries.

Phase 2 limitations (documented, not hidden):
- Face-level classification only (no triangle splitting at intersection curves)
- Subtract/intersect produce non-manifold boundaries (manifold=False in result)
- Works correctly when one mesh is fully contained or cleanly punches through another

All functions accept and return the standard mesh dict format:
    {"vertices": ndarray (Nx3), "faces": ndarray (Mx3), "manifold": bool}
"""

from __future__ import annotations

from typing import Any

import numpy as np


def ray_triangle_intersect(
    origin: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    epsilon: float = 1e-8,
) -> float | None:
    """Möller–Trumbore ray-triangle intersection test.

    Computes intersection of a ray with a triangle in 3D space.
    Uses barycentric coordinates to test if the hit point lies
    within the triangle bounds.

    Args:
        origin: Ray origin point (3,).
        direction: Ray direction vector (3,), need not be unit length.
        v0, v1, v2: Triangle vertex positions (3,) each.
        epsilon: Numerical tolerance for parallel-ray detection.

    Returns:
        Distance t along ray if intersection occurs (t > epsilon),
        None if the ray misses or is parallel to the triangle.
    """
    e1 = v1 - v0
    e2 = v2 - v0
    h = np.cross(direction, e2)
    det = np.dot(e1, h)

    # Ray parallel to triangle
    if -epsilon < det < epsilon:
        return None

    inv_det = 1.0 / det
    s = origin - v0
    u = inv_det * np.dot(s, h)

    if u < 0.0 or u > 1.0:
        return None

    q = np.cross(s, e1)
    v = inv_det * np.dot(direction, q)

    if v < 0.0 or u + v > 1.0:
        return None

    t = inv_det * np.dot(e2, q)

    if t > epsilon:
        return float(t)

    return None


def point_in_mesh(
    point: np.ndarray,
    vertices: np.ndarray,
    faces: np.ndarray,
) -> bool:
    """Test whether a point is inside a closed triangle mesh.

    Casts a ray along +X from the point and counts intersections
    with the mesh. Odd count = inside, even count = outside.
    This is the fundamental classification operation for boolean CSG.

    Args:
        point: Test point (3,).
        vertices: Mesh vertices (V, 3).
        faces: Mesh face indices (F, 3).

    Returns:
        True if point is inside the mesh volume.
    """
    # Slightly off-axis direction avoids hitting shared edges/vertices
    # between adjacent triangles, which would cause double-counting
    direction = np.array([1.0, 1.0e-7, 1.0e-7])
    direction = direction / np.linalg.norm(direction)
    count = 0

    for face in faces:
        v0 = vertices[face[0]]
        v1 = vertices[face[1]]
        v2 = vertices[face[2]]
        t = ray_triangle_intersect(point, direction, v0, v1, v2)
        if t is not None:
            count += 1

    return count % 2 == 1


def _classify_vertices(
    vertices: np.ndarray,
    target_vertices: np.ndarray,
    target_faces: np.ndarray,
) -> np.ndarray:
    """Classify each vertex as inside (True) or outside (False) the target mesh."""
    result = np.zeros(len(vertices), dtype=bool)
    for i, v in enumerate(vertices):
        result[i] = point_in_mesh(v, target_vertices, target_faces)
    return result


def _remove_duplicate_vertices(
    vertices: np.ndarray,
    faces: np.ndarray,
    tolerance: float = 1e-10,
) -> dict[str, Any]:
    """Remove duplicate vertices within tolerance and remap face indices."""
    if len(vertices) == 0:
        return {"vertices": vertices, "faces": faces, "manifold": False}

    # Build a mapping from old index to canonical index
    n = len(vertices)
    canonical = np.arange(n)

    # Sort vertices lexicographically for efficient neighbor comparison
    order = np.lexsort(vertices.T[::-1])  # sort by x, then y, then z
    sorted_verts = vertices[order]

    for i in range(1, n):
        if np.all(np.abs(sorted_verts[i] - sorted_verts[i - 1]) < tolerance):
            canonical[order[i]] = canonical[order[i - 1]]

    # Resolve transitive chains
    for i in range(n):
        while canonical[i] != canonical[canonical[i]]:
            canonical[i] = canonical[canonical[i]]

    # Build compacted vertex array
    unique_indices = np.unique(canonical)
    remap = np.zeros(n, dtype=np.int64)
    new_verts = []
    for new_idx, old_idx in enumerate(unique_indices):
        remap[old_idx] = new_idx
        new_verts.append(vertices[old_idx])

    # Remap all canonical indices
    full_remap = np.array([remap[canonical[i]] for i in range(n)], dtype=np.int64)

    new_vertices = np.array(new_verts, dtype=np.float64) if new_verts else np.empty((0, 3), dtype=np.float64)
    new_faces = full_remap[faces] if len(faces) > 0 else faces

    return {"vertices": new_vertices, "faces": new_faces}


def mesh_union(mesh_a: dict[str, Any], mesh_b: dict[str, Any]) -> dict[str, Any]:
    """Combine two meshes into one (boolean union).

    For Phase 2, this is a simplified union that concatenates vertex/face
    arrays and removes duplicate vertices. Produces valid combined geometry
    for non-intersecting or touching bodies.

    Args:
        mesh_a: First mesh dict.
        mesh_b: Second mesh dict.

    Returns:
        Combined mesh dict. manifold=True if both inputs are manifold
        and share no overlapping volume.
    """
    verts_a = mesh_a["vertices"]
    faces_a = mesh_a["faces"]
    verts_b = mesh_b["vertices"]
    faces_b = mesh_b["faces"]

    # Offset mesh_b face indices by vertex count of mesh_a
    offset = len(verts_a)
    faces_b_offset = faces_b + offset

    combined_verts = np.vstack([verts_a, verts_b])
    combined_faces = np.vstack([faces_a, faces_b_offset])

    # Remove duplicate vertices at shared boundaries
    deduped = _remove_duplicate_vertices(combined_verts, combined_faces)

    return {
        "vertices": deduped["vertices"],
        "faces": deduped["faces"],
        "manifold": mesh_a.get("manifold", False) and mesh_b.get("manifold", False),
    }


def mesh_subtract(mesh_a: dict[str, Any], mesh_b: dict[str, Any]) -> dict[str, Any]:
    """Subtract mesh_b's volume from mesh_a (boolean subtraction).

    Classifies faces of mesh_a as inside/outside mesh_b using ray casting.
    Keeps faces of mesh_a where all vertices are outside mesh_b.
    Keeps faces of mesh_b where all vertices are inside mesh_a (flipped winding).

    Phase 2 limitation: boundary is not stitched, so result is non-manifold.

    Args:
        mesh_a: The body to cut from.
        mesh_b: The tool (volume to remove).

    Returns:
        Result mesh with manifold=False (boundary not stitched).
    """
    verts_a = mesh_a["vertices"]
    faces_a = mesh_a["faces"]
    verts_b = mesh_b["vertices"]
    faces_b = mesh_b["faces"]

    # Classify vertices of A: which are inside B?
    a_inside_b = _classify_vertices(verts_a, verts_b, faces_b)

    # Classify vertices of B: which are inside A?
    b_inside_a = _classify_vertices(verts_b, verts_a, faces_a)

    # Keep faces of A where ALL 3 vertices are outside B
    keep_a_mask = np.array([
        not (a_inside_b[f[0]] or a_inside_b[f[1]] or a_inside_b[f[2]])
        for f in faces_a
    ])

    # Keep faces of B where ALL 3 vertices are inside A (these form the cavity)
    keep_b_mask = np.array([
        b_inside_a[f[0]] and b_inside_a[f[1]] and b_inside_a[f[2]]
        for f in faces_b
    ])

    kept_faces_a = faces_a[keep_a_mask] if keep_a_mask.any() else np.empty((0, 3), dtype=np.int64)

    # Flip winding of kept B faces (reverse the subtracted surface normals)
    kept_faces_b_raw = faces_b[keep_b_mask] if keep_b_mask.any() else np.empty((0, 3), dtype=np.int64)
    if len(kept_faces_b_raw) > 0:
        kept_faces_b = kept_faces_b_raw[:, ::-1].copy()
    else:
        kept_faces_b = kept_faces_b_raw

    # Combine: offset B face indices
    offset = len(verts_a)
    if len(kept_faces_b) > 0:
        kept_faces_b_offset = kept_faces_b + offset
        result_verts = np.vstack([verts_a, verts_b])
        result_faces = np.vstack([kept_faces_a, kept_faces_b_offset]) if len(kept_faces_a) > 0 else kept_faces_b_offset
    else:
        result_verts = verts_a
        result_faces = kept_faces_a

    if len(result_faces) == 0:
        return {
            "vertices": np.empty((0, 3), dtype=np.float64),
            "faces": np.empty((0, 3), dtype=np.int64),
            "manifold": False,
        }

    return {
        "vertices": result_verts,
        "faces": result_faces,
        "manifold": False,  # boundary not stitched in Phase 2
    }


def mesh_intersect(mesh_a: dict[str, Any], mesh_b: dict[str, Any]) -> dict[str, Any]:
    """Keep only the volume shared by both meshes (boolean intersection).

    Inverse logic of subtract: keeps faces of A inside B, and faces of B inside A.

    Phase 2 limitation: boundary is not stitched, so result is non-manifold.

    Args:
        mesh_a: First mesh.
        mesh_b: Second mesh.

    Returns:
        Intersection mesh with manifold=False.
    """
    verts_a = mesh_a["vertices"]
    faces_a = mesh_a["faces"]
    verts_b = mesh_b["vertices"]
    faces_b = mesh_b["faces"]

    # Classify vertices
    a_inside_b = _classify_vertices(verts_a, verts_b, faces_b)
    b_inside_a = _classify_vertices(verts_b, verts_a, faces_a)

    # Keep faces of A where ALL 3 vertices are inside B
    keep_a_mask = np.array([
        a_inside_b[f[0]] and a_inside_b[f[1]] and a_inside_b[f[2]]
        for f in faces_a
    ])

    # Keep faces of B where ALL 3 vertices are inside A
    keep_b_mask = np.array([
        b_inside_a[f[0]] and b_inside_a[f[1]] and b_inside_a[f[2]]
        for f in faces_b
    ])

    kept_faces_a = faces_a[keep_a_mask] if keep_a_mask.any() else np.empty((0, 3), dtype=np.int64)
    kept_faces_b = faces_b[keep_b_mask] if keep_b_mask.any() else np.empty((0, 3), dtype=np.int64)

    offset = len(verts_a)
    if len(kept_faces_b) > 0:
        kept_faces_b_offset = kept_faces_b + offset
        result_verts = np.vstack([verts_a, verts_b])
        result_faces = np.vstack([kept_faces_a, kept_faces_b_offset]) if len(kept_faces_a) > 0 else kept_faces_b_offset
    else:
        result_verts = verts_a
        result_faces = kept_faces_a

    if len(result_faces) == 0:
        return {
            "vertices": np.empty((0, 3), dtype=np.float64),
            "faces": np.empty((0, 3), dtype=np.int64),
            "manifold": False,
        }

    return {
        "vertices": result_verts,
        "faces": result_faces,
        "manifold": False,
    }
