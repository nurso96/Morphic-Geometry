"""Mesh transformations — translate, rotate, mirror, scale.

Pure functions that produce new mesh dicts without modifying the input.
Used by the Assembly system to position parts relative to each other
based on interface contracts.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def translate(mesh: dict[str, Any], offset: np.ndarray) -> dict[str, Any]:
    """Translate all vertices by an offset vector.

    Args:
        mesh: Standard mesh dict.
        offset: Translation vector (3,).

    Returns:
        New mesh with translated vertices.
    """
    offset = np.asarray(offset, dtype=np.float64)
    return {
        "vertices": mesh["vertices"] + offset,
        "faces": mesh["faces"].copy(),
        "manifold": mesh.get("manifold", False),
    }


def rotate(
    mesh: dict[str, Any],
    axis: np.ndarray,
    angle: float,
    origin: np.ndarray | None = None,
) -> dict[str, Any]:
    """Rotate all vertices around an axis by an angle (radians).

    Uses Rodrigues' rotation formula for arbitrary axis rotation.

    Args:
        mesh: Standard mesh dict.
        axis: Rotation axis (3,), will be normalized.
        angle: Rotation angle in radians.
        origin: Center of rotation (3,). Defaults to world origin.

    Returns:
        New mesh with rotated vertices.
    """
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    verts = mesh["vertices"].copy()

    if origin is not None:
        origin = np.asarray(origin, dtype=np.float64)
        verts = verts - origin

    # Rodrigues' rotation: v_rot = v*cos(a) + (k x v)*sin(a) + k*(k.v)*(1-cos(a))
    rotated = (
        verts * cos_a
        + np.cross(axis, verts) * sin_a
        + axis * np.dot(verts, axis).reshape(-1, 1) * (1 - cos_a)
    )

    if origin is not None:
        rotated = rotated + origin

    return {
        "vertices": rotated,
        "faces": mesh["faces"].copy(),
        "manifold": mesh.get("manifold", False),
    }


def mirror(
    mesh: dict[str, Any],
    plane_normal: np.ndarray,
    plane_point: np.ndarray | None = None,
) -> dict[str, Any]:
    """Mirror all vertices across a plane.

    Reverses face winding to maintain outward-facing normals after
    the reflection (a reflection is an orientation-reversing transform).

    Args:
        mesh: Standard mesh dict.
        plane_normal: Normal to the mirror plane (3,).
        plane_point: A point on the plane (3,). Defaults to origin.

    Returns:
        New mesh with mirrored vertices and reversed winding.
    """
    n = np.asarray(plane_normal, dtype=np.float64)
    n = n / np.linalg.norm(n)

    verts = mesh["vertices"].copy()

    if plane_point is not None:
        p = np.asarray(plane_point, dtype=np.float64)
        verts = verts - p

    # Reflect: v' = v - 2*(v.n)*n
    dots = np.dot(verts, n).reshape(-1, 1)
    reflected = verts - 2 * dots * n

    if plane_point is not None:
        reflected = reflected + p

    # Reverse face winding to fix normals after reflection
    faces = mesh["faces"][:, ::-1].copy()

    return {
        "vertices": reflected,
        "faces": faces,
        "manifold": mesh.get("manifold", False),
    }


def scale(
    mesh: dict[str, Any],
    factor: float | np.ndarray,
    origin: np.ndarray | None = None,
) -> dict[str, Any]:
    """Scale all vertices by a uniform or per-axis factor.

    Args:
        mesh: Standard mesh dict.
        factor: Uniform scale (float) or per-axis (3,).
        origin: Center of scaling (3,). Defaults to world origin.

    Returns:
        New mesh with scaled vertices.
    """
    factor = np.asarray(factor, dtype=np.float64)

    verts = mesh["vertices"].copy()

    if origin is not None:
        origin = np.asarray(origin, dtype=np.float64)
        verts = verts - origin

    verts = verts * factor

    if origin is not None:
        verts = verts + origin

    # Non-uniform or negative scale may break manifold
    is_uniform_positive = np.all(factor > 0) and (
        factor.ndim == 0 or np.allclose(factor, factor.flat[0])
    )
    manifold = mesh.get("manifold", False) and bool(is_uniform_positive)

    return {
        "vertices": verts,
        "faces": mesh["faces"].copy(),
        "manifold": manifold,
    }
