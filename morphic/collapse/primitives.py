"""Primitive geometry collapse — pure numpy mesh generation.

Collapse functions take a list of active constraints and produce
concrete triangle meshes. This is where the morphic field becomes
geometry: constraints in, vertices + faces out.

Every mesh produced here is manifold (watertight):
    - Every edge shared by exactly 2 faces
    - Consistent winding order (CCW = outward normal)
    - V - E + F = 2 (Euler characteristic for genus-0)
"""

from __future__ import annotations

from typing import Any

import numpy as np

from morphic.constraints import Constraint, ConstraintKind


def collapse_to_mesh(constraints: list[Constraint]) -> dict[str, Any]:
    """Collapse a list of active constraints into a triangle mesh.

    Examines CLASS constraints to determine shape type, then DIMENSION
    constraints for parameters. Pure function: same inputs → same output.

    Args:
        constraints: Active (non-retracted) constraints from a field.

    Returns:
        Dict with keys:
            vertices: ndarray shape (V, 3) — vertex positions
            faces: ndarray shape (F, 3) — triangle indices (int)
            manifold: bool — whether the mesh is watertight

    Raises:
        ValueError: If no CLASS constraint is found.
        ValueError: If the shape class is unknown.
    """
    class_constraints = [c for c in constraints if c.kind == ConstraintKind.CLASS]
    if not class_constraints:
        raise ValueError("No CLASS constraint — cannot determine shape type")

    shape_class = class_constraints[0].params_dict.get("value", "")
    dims = _extract_dimensions(constraints)

    if shape_class == "box":
        return _generate_box(dims)
    elif shape_class == "cylinder":
        return _generate_cylinder(dims)
    elif shape_class == "sphere":
        return _generate_sphere(dims)
    else:
        raise ValueError(f"Unknown shape class: {shape_class!r}")


def _extract_dimensions(constraints: list[Constraint]) -> dict[str, float]:
    """Pull all DIMENSION params into a flat dict."""
    dims: dict[str, float] = {}
    for c in constraints:
        if c.kind == ConstraintKind.DIMENSION:
            dims.update(c.params_dict)
    return dims


def _generate_box(dims: dict[str, float]) -> dict[str, Any]:
    """Generate a box mesh centered at origin.

    Args:
        dims: Must contain 'width' (x), 'height' (y), 'depth' (z).

    Returns:
        Triangle mesh: 8 vertices, 12 faces.
    """
    w = dims.get("width", 1.0) / 2
    h = dims.get("height", 1.0) / 2
    d = dims.get("depth", 1.0) / 2

    # 8 corners of the box
    vertices = np.array([
        [-w, -h, -d],  # 0: left-bottom-back
        [ w, -h, -d],  # 1: right-bottom-back
        [ w,  h, -d],  # 2: right-top-back
        [-w,  h, -d],  # 3: left-top-back
        [-w, -h,  d],  # 4: left-bottom-front
        [ w, -h,  d],  # 5: right-bottom-front
        [ w,  h,  d],  # 6: right-top-front
        [-w,  h,  d],  # 7: left-top-front
    ], dtype=np.float64)

    # 12 triangles (2 per face, CCW winding for outward normals)
    faces = np.array([
        # Front face (+z)
        [4, 5, 6], [4, 6, 7],
        # Back face (-z)
        [1, 0, 3], [1, 3, 2],
        # Right face (+x)
        [5, 1, 2], [5, 2, 6],
        # Left face (-x)
        [0, 4, 7], [0, 7, 3],
        # Top face (+y)
        [7, 6, 2], [7, 2, 3],
        # Bottom face (-y)
        [0, 1, 5], [0, 5, 4],
    ], dtype=np.int64)

    return {"vertices": vertices, "faces": faces, "manifold": True}


def _generate_cylinder(dims: dict[str, float], segments: int = 32) -> dict[str, Any]:
    """Generate a cylinder mesh centered at origin, axis along Y.

    Args:
        dims: 'radius' and 'height'. Defaults to 1.0 each.
        segments: Number of radial subdivisions.

    Returns:
        Triangle mesh with barrel quads (split to tris) + cap fans.
    """
    r = dims.get("radius", 1.0)
    h = dims.get("height", 1.0) / 2
    n = segments

    # Angles for circle sampling
    theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)

    # Bottom ring (y = -h), then top ring (y = +h)
    bottom_ring = np.column_stack([r * cos_t, np.full(n, -h), r * sin_t])
    top_ring = np.column_stack([r * cos_t, np.full(n, h), r * sin_t])

    # Cap centers
    bottom_center = np.array([[0.0, -h, 0.0]])
    top_center = np.array([[0.0, h, 0.0]])

    # Vertex layout: [bottom_ring(0..n-1), top_ring(n..2n-1),
    #                  bottom_center(2n), top_center(2n+1)]
    vertices = np.vstack([bottom_ring, top_ring, bottom_center, top_center])
    bc_idx = 2 * n      # bottom center index
    tc_idx = 2 * n + 1  # top center index

    faces_list = []

    for i in range(n):
        j = (i + 1) % n

        # Barrel quad → 2 triangles (CCW when viewed from outside)
        # Bottom-left=i, bottom-right=j, top-right=n+j, top-left=n+i
        faces_list.append([i, j, n + j])
        faces_list.append([i, n + j, n + i])

        # Bottom cap triangle (CCW when viewed from below, i.e. -Y)
        faces_list.append([bc_idx, j, i])

        # Top cap triangle (CCW when viewed from above, i.e. +Y)
        faces_list.append([tc_idx, n + i, n + j])

    faces = np.array(faces_list, dtype=np.int64)

    return {"vertices": vertices, "faces": faces, "manifold": True}


def _generate_sphere(
    dims: dict[str, float], rings: int = 16, segments: int = 32
) -> dict[str, Any]:
    """Generate a UV-sphere mesh centered at origin.

    Args:
        dims: 'radius'. Defaults to 1.0.
        rings: Number of latitude bands (excluding poles).
        segments: Number of longitude subdivisions.

    Returns:
        Triangle mesh with quad strips (split to tris) + pole fans.
    """
    r = dims.get("radius", 1.0)

    # Latitude angles: from +Y pole to -Y pole
    phi = np.linspace(0, np.pi, rings + 2)  # includes poles
    theta = np.linspace(0, 2 * np.pi, segments, endpoint=False)

    # Generate vertices ring by ring
    verts_list = []

    # North pole
    verts_list.append([0.0, r, 0.0])

    # Interior rings (1..rings inclusive)
    for i in range(1, rings + 1):
        sp = np.sin(phi[i])
        cp = np.cos(phi[i])
        for j in range(segments):
            x = r * sp * np.cos(theta[j])
            y = r * cp
            z = r * sp * np.sin(theta[j])
            verts_list.append([x, y, z])

    # South pole
    verts_list.append([0.0, -r, 0.0])

    vertices = np.array(verts_list, dtype=np.float64)

    north_pole = 0
    south_pole = len(vertices) - 1

    faces_list = []

    # North pole fan: connect pole to first ring
    for j in range(segments):
        j_next = (j + 1) % segments
        v0 = 1 + j
        v1 = 1 + j_next
        faces_list.append([north_pole, v0, v1])

    # Quad strips between interior rings
    for i in range(rings - 1):
        ring_start = 1 + i * segments
        next_ring_start = 1 + (i + 1) * segments
        for j in range(segments):
            j_next = (j + 1) % segments
            tl = ring_start + j
            tr = ring_start + j_next
            bl = next_ring_start + j
            br = next_ring_start + j_next
            faces_list.append([tl, bl, br])
            faces_list.append([tl, br, tr])

    # South pole fan: connect last ring to pole
    last_ring_start = 1 + (rings - 1) * segments
    for j in range(segments):
        j_next = (j + 1) % segments
        v0 = last_ring_start + j
        v1 = last_ring_start + j_next
        faces_list.append([v0, south_pole, v1])

    faces = np.array(faces_list, dtype=np.int64)

    return {"vertices": vertices, "faces": faces, "manifold": True}
