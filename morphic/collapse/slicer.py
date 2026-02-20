"""Mesh slicer — intersect triangle mesh with horizontal planes.

Cuts a triangle mesh into layers at regular Z-height intervals.
Each layer produces one or more closed contours (polygons) that
represent the cross-section of the mesh at that height.

This is the bridge between collapsed geometry and toolpath generation.
For the morphic pipeline, it replaces the traditional STL→slicer step.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class LayerContour:
    """A single closed contour at a specific Z height.

    Attributes:
        points: Ordered 2D points (N, 2) forming the closed loop.
        z: The Z height of this contour.
        is_hole: True if this contour is a hole (inner boundary).
    """

    points: np.ndarray
    z: float
    is_hole: bool = False


@dataclass
class Layer:
    """A complete slice at one Z height.

    May contain multiple contours: outer perimeters and inner holes.

    Attributes:
        z: Layer height in mm.
        contours: List of closed contours at this height.
    """

    z: float
    contours: list[LayerContour] = field(default_factory=list)


def _edge_plane_intersection(
    v_below: np.ndarray,
    v_above: np.ndarray,
    z: float,
) -> np.ndarray:
    """Find the XY point where an edge crosses a Z plane.

    Linear interpolation between the two vertices.
    """
    t = (z - v_below[2]) / (v_above[2] - v_below[2])
    x = v_below[0] + t * (v_above[0] - v_below[0])
    y = v_below[1] + t * (v_above[1] - v_below[1])
    return np.array([x, y])


def _intersect_triangle_with_plane(
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    z: float,
    epsilon: float = 1e-10,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Find the line segment where a triangle intersects a Z plane.

    Returns two 2D points (the segment endpoints) or None if the
    triangle doesn't cross the plane.
    """
    # Classify vertices as above, below, or on the plane
    dists = np.array([v0[2] - z, v1[2] - z, v2[2] - z])
    above = dists > epsilon
    below = dists < -epsilon

    n_above = above.sum()
    n_below = below.sum()

    # No crossing if all on same side
    if n_above == 0 or n_below == 0:
        return None

    verts = [v0, v1, v2]
    points = []

    # Check each edge for crossing
    for i in range(3):
        j = (i + 1) % 3
        if (above[i] and below[j]) or (below[i] and above[j]):
            if dists[i] < dists[j]:
                pt = _edge_plane_intersection(verts[i], verts[j], z)
            else:
                pt = _edge_plane_intersection(verts[j], verts[i], z)
            points.append(pt)

    # Also check vertex-on-plane cases
    for i in range(3):
        if abs(dists[i]) <= epsilon:
            points.append(np.array([verts[i][0], verts[i][1]]))

    if len(points) < 2:
        return None

    return (points[0], points[1])


def _chain_segments(
    segments: list[tuple[np.ndarray, np.ndarray]],
    tolerance: float = 1e-6,
) -> list[np.ndarray]:
    """Chain line segments into closed contours.

    Segments are unordered pairs of 2D points. This function connects
    endpoint-to-endpoint to form closed polygons.

    Returns list of contour arrays, each (N, 2).
    """
    if not segments:
        return []

    # Build adjacency: map each point to segments that touch it
    remaining = list(range(len(segments)))
    contours = []

    while remaining:
        # Start a new contour from the first remaining segment
        idx = remaining.pop(0)
        chain = [segments[idx][0], segments[idx][1]]

        changed = True
        while changed:
            changed = False
            for i in list(remaining):
                p0, p1 = segments[i]
                # Try to attach to end of chain
                if np.linalg.norm(chain[-1] - p0) < tolerance:
                    chain.append(p1)
                    remaining.remove(i)
                    changed = True
                elif np.linalg.norm(chain[-1] - p1) < tolerance:
                    chain.append(p0)
                    remaining.remove(i)
                    changed = True
                # Try to attach to start of chain
                elif np.linalg.norm(chain[0] - p1) < tolerance:
                    chain.insert(0, p0)
                    remaining.remove(i)
                    changed = True
                elif np.linalg.norm(chain[0] - p0) < tolerance:
                    chain.insert(0, p1)
                    remaining.remove(i)
                    changed = True

        # Close the contour if endpoints match
        if len(chain) >= 3 and np.linalg.norm(chain[0] - chain[-1]) < tolerance:
            chain = chain[:-1]  # remove duplicate closing point

        if len(chain) >= 3:
            contours.append(np.array(chain))

    return contours


def _contour_area_signed(points: np.ndarray) -> float:
    """Compute signed area of a 2D polygon (shoelace formula).

    Positive = CCW (outer), Negative = CW (hole).
    """
    n = len(points)
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += points[i][0] * points[j][1]
        area -= points[j][0] * points[i][1]
    return area / 2.0


def slice_mesh(
    mesh: dict[str, Any],
    layer_height: float,
    z_min: float | None = None,
    z_max: float | None = None,
) -> list[Layer]:
    """Slice a triangle mesh into horizontal layers.

    Intersects the mesh with horizontal planes at regular Z intervals.
    Each plane intersection produces line segments that are chained into
    closed contours.

    Args:
        mesh: Standard mesh dict with 'vertices' (V,3) and 'faces' (F,3).
        layer_height: Distance between layers in mm.
        z_min: Start height. Defaults to mesh minimum Z + layer_height/2.
        z_max: End height. Defaults to mesh maximum Z.

    Returns:
        List of Layer objects, one per Z height.
    """
    vertices = mesh["vertices"]
    faces = mesh["faces"]

    if len(faces) == 0:
        return []

    if z_min is None:
        z_min = vertices[:, 2].min() + layer_height / 2
    if z_max is None:
        z_max = vertices[:, 2].max()

    layers = []
    z = z_min

    while z < z_max:
        # Find all triangle-plane intersections at this Z
        segments = []
        for face in faces:
            v0 = vertices[face[0]]
            v1 = vertices[face[1]]
            v2 = vertices[face[2]]
            result = _intersect_triangle_with_plane(v0, v1, v2, z)
            if result is not None:
                segments.append(result)

        # Chain segments into contours
        contour_arrays = _chain_segments(segments)

        layer = Layer(z=z)
        if len(contour_arrays) == 1:
            # Single contour is always an outer boundary
            pts = contour_arrays[0]
            area = _contour_area_signed(pts)
            if area < 0:
                pts = pts[::-1]  # reverse to CCW
            layer.contours.append(LayerContour(
                points=pts, z=z, is_hole=False,
            ))
        else:
            # Multiple contours: largest by area is outer, rest are holes
            areas = [(abs(_contour_area_signed(pts)), i, pts)
                     for i, pts in enumerate(contour_arrays)]
            areas.sort(reverse=True)  # largest first
            for rank, (abs_area, _, pts) in enumerate(areas):
                signed = _contour_area_signed(pts)
                if rank == 0:
                    # Outer boundary: ensure CCW (positive area)
                    if signed < 0:
                        pts = pts[::-1]
                    is_hole = False
                else:
                    # Inner boundary (hole): ensure CW (negative area)
                    if signed > 0:
                        pts = pts[::-1]
                    is_hole = True
                layer.contours.append(LayerContour(
                    points=pts, z=z, is_hole=is_hole,
                ))

        layers.append(layer)
        z += layer_height

    return layers
