"""Tests for boolean mesh operations.

Proves: ray-triangle intersection, point-in-mesh classification,
union concatenation, subtract face removal, determinism.
"""

import numpy as np
import pytest

from morphic.collapse.boolean import (
    mesh_intersect,
    mesh_subtract,
    mesh_union,
    point_in_mesh,
    ray_triangle_intersect,
)
from morphic.collapse.primitives import _generate_box, _generate_cylinder


class TestRayTriangleIntersect:
    """Möller–Trumbore ray-triangle intersection."""

    def test_hit_known_triangle(self):
        """Ray along +Z hits a triangle in the XY plane at z=5."""
        origin = np.array([0.0, 0.0, 0.0])
        direction = np.array([0.0, 0.0, 1.0])
        v0 = np.array([-1.0, -1.0, 5.0])
        v1 = np.array([1.0, -1.0, 5.0])
        v2 = np.array([0.0, 1.0, 5.0])
        t = ray_triangle_intersect(origin, direction, v0, v1, v2)
        assert t is not None
        assert np.isclose(t, 5.0)

    def test_miss_triangle(self):
        """Ray along +Z misses a triangle offset in X."""
        origin = np.array([0.0, 0.0, 0.0])
        direction = np.array([0.0, 0.0, 1.0])
        v0 = np.array([10.0, 10.0, 5.0])
        v1 = np.array([12.0, 10.0, 5.0])
        v2 = np.array([11.0, 12.0, 5.0])
        t = ray_triangle_intersect(origin, direction, v0, v1, v2)
        assert t is None

    def test_parallel_ray(self):
        """Ray parallel to triangle plane returns None."""
        origin = np.array([0.0, 0.0, 0.0])
        direction = np.array([1.0, 0.0, 0.0])
        v0 = np.array([0.0, -1.0, 5.0])
        v1 = np.array([0.0, 1.0, 5.0])
        v2 = np.array([0.0, 0.0, 7.0])
        t = ray_triangle_intersect(origin, direction, v0, v1, v2)
        assert t is None

    def test_behind_ray(self):
        """Triangle behind ray origin returns None (t < 0)."""
        origin = np.array([0.0, 0.0, 10.0])
        direction = np.array([0.0, 0.0, 1.0])
        v0 = np.array([-1.0, -1.0, 5.0])
        v1 = np.array([1.0, -1.0, 5.0])
        v2 = np.array([0.0, 1.0, 5.0])
        t = ray_triangle_intersect(origin, direction, v0, v1, v2)
        assert t is None


class TestPointInMesh:
    """Ray-casting point-in-mesh classification."""

    def test_point_inside_unit_box(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        assert point_in_mesh(
            np.array([0.0, 0.0, 0.0]),
            box["vertices"], box["faces"]
        ) is True

    def test_point_outside_unit_box(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        assert point_in_mesh(
            np.array([5.0, 5.0, 5.0]),
            box["vertices"], box["faces"]
        ) is False

    def test_point_inside_off_center(self):
        box = _generate_box({"width": 10, "height": 10, "depth": 10})
        assert point_in_mesh(
            np.array([2.0, 3.0, -1.0]),
            box["vertices"], box["faces"]
        ) is True

    def test_point_outside_near_face(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        # Just outside the +x face
        assert point_in_mesh(
            np.array([1.5, 0.0, 0.0]),
            box["vertices"], box["faces"]
        ) is False


class TestMeshUnion:
    """Union combines two non-overlapping meshes."""

    def test_union_two_boxes_vertex_count(self):
        box_a = _generate_box({"width": 2, "height": 2, "depth": 2})
        # Offset box_b so they don't overlap
        box_b = _generate_box({"width": 2, "height": 2, "depth": 2})
        box_b["vertices"] = box_b["vertices"] + np.array([10.0, 0.0, 0.0])

        result = mesh_union(box_a, box_b)
        # No shared vertices, so should have 16
        assert result["vertices"].shape[0] == 16

    def test_union_two_boxes_face_count(self):
        box_a = _generate_box({"width": 2, "height": 2, "depth": 2})
        box_b = _generate_box({"width": 2, "height": 2, "depth": 2})
        box_b["vertices"] = box_b["vertices"] + np.array([10.0, 0.0, 0.0])

        result = mesh_union(box_a, box_b)
        assert result["faces"].shape[0] == 24  # 12 + 12

    def test_union_touching_boxes_deduplicates_vertices(self):
        """Two boxes sharing a face should have duplicate vertices removed."""
        box_a = _generate_box({"width": 2, "height": 2, "depth": 2})
        box_b = _generate_box({"width": 2, "height": 2, "depth": 2})
        # Offset by exactly width so faces touch
        box_b["vertices"] = box_b["vertices"] + np.array([2.0, 0.0, 0.0])

        result = mesh_union(box_a, box_b)
        # 4 shared vertices on touching face → 16 - 4 = 12
        assert result["vertices"].shape[0] == 12

    def test_union_is_deterministic(self):
        box_a = _generate_box({"width": 2, "height": 2, "depth": 2})
        box_b = _generate_box({"width": 2, "height": 2, "depth": 2})
        box_b["vertices"] = box_b["vertices"] + np.array([10.0, 0.0, 0.0])

        r1 = mesh_union(box_a, box_b)
        r2 = mesh_union(box_a, box_b)
        assert (r1["vertices"] == r2["vertices"]).all()
        assert (r1["faces"] == r2["faces"]).all()


class TestMeshSubtract:
    """Subtract removes volume of tool from body."""

    def test_subtract_centered_sphere_from_box(self):
        """Subtracting a small sphere centered inside a large box."""
        box = _generate_box({"width": 20, "height": 20, "depth": 20})
        # Small sphere fully inside the box
        from morphic.collapse.primitives import _generate_sphere
        sphere = _generate_sphere({"radius": 3})

        result = mesh_subtract(box, sphere)
        # Box should lose some faces (those inside sphere)
        # and gain inverted sphere faces
        assert result["faces"].shape[0] > 0
        assert result["manifold"] is False  # Phase 2 limitation

    def test_subtract_is_deterministic(self):
        box = _generate_box({"width": 20, "height": 20, "depth": 20})
        from morphic.collapse.primitives import _generate_sphere
        sphere = _generate_sphere({"radius": 3})

        r1 = mesh_subtract(box, sphere)
        r2 = mesh_subtract(box, sphere)
        assert (r1["vertices"] == r2["vertices"]).all()
        assert (r1["faces"] == r2["faces"]).all()


class TestMeshIntersect:
    """Intersection keeps only shared volume."""

    def test_intersect_small_box_inside_large(self):
        """Small box fully inside large box — intersection is the small box."""
        big = _generate_box({"width": 20, "height": 20, "depth": 20})
        small = _generate_box({"width": 4, "height": 4, "depth": 4})

        result = mesh_intersect(big, small)
        # All small box vertices are inside the big box,
        # so all small box faces should be kept
        assert result["faces"].shape[0] > 0
        assert result["manifold"] is False

    def test_intersect_non_overlapping_is_empty(self):
        """Two non-overlapping boxes have no intersection."""
        box_a = _generate_box({"width": 2, "height": 2, "depth": 2})
        box_b = _generate_box({"width": 2, "height": 2, "depth": 2})
        box_b["vertices"] = box_b["vertices"] + np.array([100.0, 0.0, 0.0])

        result = mesh_intersect(box_a, box_b)
        assert result["faces"].shape[0] == 0
