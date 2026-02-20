"""Profile extrusion and revolution — 2D sketch to 3D solid.

The bridge from flat profiles to volumetric geometry. Takes a 2D polygon
(the "sketch") and sweeps it into 3D through linear extrusion or
axial revolution.

Phase 2 supports:
- Linear extrusion along an arbitrary direction vector
- Axial revolution around the Y axis
- Fan triangulation for convex polygon meshing
"""

from __future__ import annotations

from typing import Any

import numpy as np


def triangulate_polygon(points_2d: np.ndarray) -> np.ndarray:
    """Triangulate a convex polygon using fan triangulation.

    Picks vertex 0 as the fan center and creates triangles (0, i, i+1)
    for i in 1..n-2. This produces a valid triangulation for convex polygons.

    Args:
        points_2d: Polygon vertices (N, 2) in CCW order.

    Returns:
        Face indices (N-2, 3) referencing the input vertex array.

    Raises:
        ValueError: If polygon has fewer than 3 vertices.
    """
    n = len(points_2d)
    if n < 3:
        raise ValueError(f"Polygon needs at least 3 vertices, got {n}")

    faces = []
    for i in range(1, n - 1):
        faces.append([0, i, i + 1])

    return np.array(faces, dtype=np.int64)


def extrude_profile(
    profile_2d: np.ndarray,
    direction: np.ndarray,
    distance: float,
) -> dict[str, Any]:
    """Extrude a 2D profile along a direction vector to create a solid.

    The profile defines the cross-section in its local plane. Extrusion
    creates:
    - Bottom face: the original profile, triangulated
    - Top face: profile offset by direction * distance, reversed winding
    - Side walls: quad strips between bottom and top edges, split to triangles

    Args:
        profile_2d: Profile vertices (N, 2) in CCW order.
        direction: Extrusion direction (3,), will be normalized.
        distance: How far to extrude.

    Returns:
        Triangle mesh dict with vertices, faces, manifold flag.
    """
    profile_2d = np.asarray(profile_2d, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)

    # Normalize direction
    d_len = np.linalg.norm(direction)
    if d_len < 1e-12:
        raise ValueError("Extrusion direction cannot be zero-length")
    direction = direction / d_len

    n = len(profile_2d)
    offset_vec = direction * distance

    # Create 3D vertices: bottom profile at z=0 plane, top profile offset
    # Profile is in XY plane by default (z=0)
    bottom_verts = np.column_stack([
        profile_2d[:, 0],
        profile_2d[:, 1],
        np.zeros(n),
    ])
    top_verts = bottom_verts + offset_vec

    # Vertex layout: [bottom(0..n-1), top(n..2n-1)]
    vertices = np.vstack([bottom_verts, top_verts])

    faces_list = []

    # Bottom face: fan triangulation (reverse winding for outward normal facing -direction)
    bottom_tris = triangulate_polygon(profile_2d)
    for tri in bottom_tris:
        faces_list.append([tri[0], tri[2], tri[1]])  # reversed winding

    # Top face: fan triangulation (original winding for outward normal facing +direction)
    for tri in bottom_tris:
        faces_list.append([n + tri[0], n + tri[1], n + tri[2]])

    # Side walls: quad strip between bottom and top edges
    for i in range(n):
        j = (i + 1) % n
        # Bottom edge: i→j, Top edge: n+i→n+j
        # Two triangles per quad, CCW when viewed from outside
        faces_list.append([i, j, n + j])
        faces_list.append([i, n + j, n + i])

    faces = np.array(faces_list, dtype=np.int64)

    return {"vertices": vertices, "faces": faces, "manifold": True}


def revolve_profile(
    profile_2d: np.ndarray,
    axis: str = "y",
    angle: float = 2 * np.pi,
    segments: int = 32,
) -> dict[str, Any]:
    """Revolve a 2D profile around an axis to create a solid of revolution.

    The profile is defined in the XY plane. Points are revolved around
    the specified axis. For a full revolution (angle = 2*pi), the mesh
    is closed. For partial revolution, end caps are added.

    Args:
        profile_2d: Profile vertices (N, 2) in the XY plane.
            Column 0 = radial distance from axis, Column 1 = axial position.
        axis: Revolution axis ("y" supported in Phase 2).
        angle: Revolution angle in radians (default: full 2*pi).
        segments: Number of angular subdivisions.

    Returns:
        Triangle mesh dict.

    Raises:
        ValueError: If axis is not supported.
    """
    if axis != "y":
        raise ValueError(f"Only 'y' axis revolution supported in Phase 2, got {axis!r}")

    profile_2d = np.asarray(profile_2d, dtype=np.float64)
    n_profile = len(profile_2d)
    full_revolution = bool(np.isclose(angle, 2 * np.pi, atol=1e-6))

    # Number of angular steps (for full revolution, don't duplicate last ring)
    n_steps = segments if full_revolution else segments + 1
    theta = np.linspace(0, angle, n_steps, endpoint=not full_revolution)

    # Generate vertices: rotate profile around Y axis
    # profile_2d[:, 0] = radial distance (X in XZ plane)
    # profile_2d[:, 1] = Y position (stays constant)
    verts_list = []
    for t in theta:
        cos_t = np.cos(t)
        sin_t = np.sin(t)
        for p in profile_2d:
            r = p[0]  # radial distance
            y = p[1]  # axial position
            x = r * cos_t
            z = r * sin_t
            verts_list.append([x, y, z])

    vertices = np.array(verts_list, dtype=np.float64)

    faces_list = []

    # Connect consecutive rings with quad strips
    n_ring_pairs = segments if full_revolution else segments
    for step in range(n_ring_pairs):
        ring_a = step * n_profile
        ring_b = ((step + 1) % n_steps) * n_profile

        for i in range(n_profile):
            # Quad between profile points i and (i+1)%n, across rings a and b
            # This closes the profile loop (last point connects to first)
            j = (i + 1) % n_profile
            a0 = ring_a + i
            a1 = ring_a + j
            b0 = ring_b + i
            b1 = ring_b + j

            faces_list.append([a0, a1, b1])
            faces_list.append([a0, b1, b0])

    # End caps for partial revolution
    if not full_revolution:
        # Start cap: first ring, fan triangulation
        start_tris = triangulate_polygon(profile_2d)
        for tri in start_tris:
            faces_list.append([tri[0], tri[2], tri[1]])  # reversed for inward-facing

        # End cap: last ring
        last_ring_start = (n_steps - 1) * n_profile
        for tri in start_tris:
            faces_list.append([
                last_ring_start + tri[0],
                last_ring_start + tri[1],
                last_ring_start + tri[2],
            ])

    faces = np.array(faces_list, dtype=np.int64)

    return {
        "vertices": vertices,
        "faces": faces,
        "manifold": full_revolution,
    }
