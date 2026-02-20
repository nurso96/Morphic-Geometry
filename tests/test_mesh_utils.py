"""Tests for mesh utility functions.

Proves: face normal computation, degenerate removal, bounding box,
vertex optimization, mesh statistics.
"""

import numpy as np
import pytest

from morphic.collapse.mesh import (
    compute_bounding_box,
    compute_face_normal,
    mesh_stats,
    optimize_vertices,
    remove_degenerate_faces,
)
from morphic.collapse.primitives import _generate_box


class TestComputeFaceNormal:
    """Unit normal from triangle vertices."""

    def test_xy_plane_triangle(self):
        """Triangle in XY plane has +Z normal."""
        v0 = np.array([0.0, 0.0, 0.0])
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([0.0, 1.0, 0.0])
        normal = compute_face_normal(v0, v1, v2)
        assert np.allclose(normal, [0, 0, 1])

    def test_unit_length(self):
        """Normal is unit length."""
        v0 = np.array([0.0, 0.0, 0.0])
        v1 = np.array([5.0, 0.0, 0.0])
        v2 = np.array([0.0, 3.0, 0.0])
        normal = compute_face_normal(v0, v1, v2)
        assert np.isclose(np.linalg.norm(normal), 1.0)

    def test_degenerate_returns_zero(self):
        """Collinear vertices produce zero normal."""
        v0 = np.array([0.0, 0.0, 0.0])
        v1 = np.array([1.0, 0.0, 0.0])
        v2 = np.array([2.0, 0.0, 0.0])
        normal = compute_face_normal(v0, v1, v2)
        assert np.allclose(normal, [0, 0, 0])


class TestRemoveDegenerateFaces:
    """Degenerate triangle removal."""

    def test_keeps_valid_faces(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = remove_degenerate_faces(box["vertices"], box["faces"])
        assert result["faces"].shape[0] == 12

    def test_removes_zero_area(self):
        """Triangle with coincident vertices is removed."""
        verts = np.array([
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ])
        faces = np.array([
            [0, 1, 2],  # valid
            [0, 0, 1],  # degenerate: two vertices coincide
        ], dtype=np.int64)
        result = remove_degenerate_faces(verts, faces)
        assert result["faces"].shape[0] == 1

    def test_empty_input(self):
        verts = np.empty((0, 3), dtype=np.float64)
        faces = np.empty((0, 3), dtype=np.int64)
        result = remove_degenerate_faces(verts, faces)
        assert result["faces"].shape[0] == 0


class TestComputeBoundingBox:
    """Axis-aligned bounding box."""

    def test_unit_box(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        bbox = compute_bounding_box(box["vertices"])
        assert np.allclose(bbox["min"], [-1, -1, -1])
        assert np.allclose(bbox["max"], [1, 1, 1])
        assert np.allclose(bbox["size"], [2, 2, 2])

    def test_asymmetric_box(self):
        box = _generate_box({"width": 10, "height": 4, "depth": 6})
        bbox = compute_bounding_box(box["vertices"])
        assert np.allclose(bbox["size"], [10, 4, 6])

    def test_empty_raises(self):
        with pytest.raises(ValueError, match="empty"):
            compute_bounding_box(np.empty((0, 3), dtype=np.float64))


class TestOptimizeVertices:
    """Unreferenced vertex removal."""

    def test_removes_unused_vertices(self):
        """Vertices not referenced by any face are removed."""
        verts = np.array([
            [0.0, 0.0, 0.0],  # 0: used
            [1.0, 0.0, 0.0],  # 1: used
            [0.0, 1.0, 0.0],  # 2: used
            [9.0, 9.0, 9.0],  # 3: UNUSED
        ])
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        result = optimize_vertices(verts, faces)
        assert result["vertices"].shape[0] == 3
        assert result["faces"].shape == (1, 3)

    def test_remaps_indices(self):
        """Face indices point to correct vertices after compaction."""
        verts = np.array([
            [9.0, 9.0, 9.0],  # 0: UNUSED
            [0.0, 0.0, 0.0],  # 1: used
            [1.0, 0.0, 0.0],  # 2: used
            [0.0, 1.0, 0.0],  # 3: used
        ])
        faces = np.array([[1, 2, 3]], dtype=np.int64)
        result = optimize_vertices(verts, faces)
        assert result["vertices"].shape[0] == 3
        # Face should reference 0, 1, 2 after compaction
        assert result["faces"][0][0] == 0
        assert result["faces"][0][1] == 1
        assert result["faces"][0][2] == 2

    def test_empty_faces(self):
        verts = np.array([[0.0, 0.0, 0.0]])
        faces = np.empty((0, 3), dtype=np.int64)
        result = optimize_vertices(verts, faces)
        assert result["vertices"].shape[0] == 0


class TestMeshStats:
    """Mesh summary statistics."""

    def test_box_stats(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        stats = mesh_stats(box["vertices"], box["faces"])
        assert stats["vertex_count"] == 8
        assert stats["face_count"] == 12
        # Surface area of 2x2x2 cube = 6 * 4 = 24
        assert np.isclose(stats["total_area"], 24.0)

    def test_bbox_in_stats(self):
        box = _generate_box({"width": 10, "height": 4, "depth": 6})
        stats = mesh_stats(box["vertices"], box["faces"])
        assert np.allclose(stats["bbox"]["size"], [10, 4, 6])
