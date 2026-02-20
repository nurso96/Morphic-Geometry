"""Tests for mesh slicer.

Proves: plane-triangle intersection, segment chaining, layer generation,
contour closure, hole detection, and slicing of primitive shapes.
"""

import numpy as np
import pytest

from morphic.collapse.primitives import _generate_box, _generate_cylinder
from morphic.collapse.slicer import (
    Layer,
    LayerContour,
    _chain_segments,
    _contour_area_signed,
    _intersect_triangle_with_plane,
    slice_mesh,
)


class TestTrianglePlaneIntersection:
    """Single triangle vs horizontal plane."""

    def test_crossing_triangle(self):
        """Triangle spanning z=0 produces two intersection points."""
        v0 = np.array([0.0, 0.0, -1.0])
        v1 = np.array([1.0, 0.0, 1.0])
        v2 = np.array([0.0, 1.0, 1.0])
        result = _intersect_triangle_with_plane(v0, v1, v2, 0.0)
        assert result is not None
        p0, p1 = result
        assert len(p0) == 2  # 2D points
        assert len(p1) == 2

    def test_triangle_above_plane(self):
        """Triangle entirely above plane returns None."""
        v0 = np.array([0.0, 0.0, 5.0])
        v1 = np.array([1.0, 0.0, 6.0])
        v2 = np.array([0.0, 1.0, 7.0])
        result = _intersect_triangle_with_plane(v0, v1, v2, 0.0)
        assert result is None

    def test_triangle_below_plane(self):
        """Triangle entirely below plane returns None."""
        v0 = np.array([0.0, 0.0, -5.0])
        v1 = np.array([1.0, 0.0, -6.0])
        v2 = np.array([0.0, 1.0, -7.0])
        result = _intersect_triangle_with_plane(v0, v1, v2, 0.0)
        assert result is None

    def test_intersection_z_correct(self):
        """Intersection points lie at the correct Z height (projected to 2D)."""
        v0 = np.array([0.0, 0.0, -1.0])
        v1 = np.array([2.0, 0.0, 1.0])
        v2 = np.array([0.0, 2.0, 1.0])
        result = _intersect_triangle_with_plane(v0, v1, v2, 0.0)
        assert result is not None
        # The points should be at t=0.5 along edges from v0
        # v0→v1 at z=0: x=1.0, y=0.0
        # v0→v2 at z=0: x=0.0, y=1.0
        p0, p1 = result
        points = sorted([tuple(p0), tuple(p1)])
        assert np.allclose(points[0], [0.0, 1.0], atol=1e-10) or \
               np.allclose(points[1], [1.0, 0.0], atol=1e-10)


class TestSegmentChaining:
    """Chaining line segments into closed contours."""

    def test_square_contour(self):
        """Four segments forming a square chain into one contour."""
        segments = [
            (np.array([0, 0]), np.array([1, 0])),
            (np.array([1, 0]), np.array([1, 1])),
            (np.array([1, 1]), np.array([0, 1])),
            (np.array([0, 1]), np.array([0, 0])),
        ]
        contours = _chain_segments(segments)
        assert len(contours) == 1
        assert len(contours[0]) == 4

    def test_unordered_segments(self):
        """Segments in random order still chain correctly."""
        segments = [
            (np.array([1, 1]), np.array([0, 1])),
            (np.array([0, 0]), np.array([1, 0])),
            (np.array([0, 1]), np.array([0, 0])),
            (np.array([1, 0]), np.array([1, 1])),
        ]
        contours = _chain_segments(segments)
        assert len(contours) == 1
        assert len(contours[0]) >= 4

    def test_empty_segments(self):
        contours = _chain_segments([])
        assert len(contours) == 0


class TestContourArea:
    """Signed area for CCW/CW detection."""

    def test_ccw_square_positive(self):
        points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        assert _contour_area_signed(points) > 0

    def test_cw_square_negative(self):
        points = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=float)
        assert _contour_area_signed(points) < 0

    def test_unit_square_area_magnitude(self):
        points = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=float)
        assert np.isclose(abs(_contour_area_signed(points)), 1.0)


class TestSliceMesh:
    """Full mesh slicing."""

    def test_slice_box_produces_layers(self):
        """A 10mm-tall box sliced at 1mm layers produces ~10 layers."""
        box = _generate_box({"width": 20, "height": 10, "depth": 20})
        layers = slice_mesh(box, layer_height=1.0)
        assert len(layers) >= 8  # some margin for offset

    def test_each_layer_has_contour(self):
        """Each layer of a solid box has at least one contour."""
        box = _generate_box({"width": 20, "height": 10, "depth": 20})
        layers = slice_mesh(box, layer_height=1.0)
        for layer in layers:
            assert len(layer.contours) >= 1, f"Layer at z={layer.z} has no contours"

    def test_box_contours_are_rectangular(self):
        """Box cross-sections should have 4+ points (rectangular outline)."""
        box = _generate_box({"width": 20, "height": 10, "depth": 20})
        layers = slice_mesh(box, layer_height=2.0)
        for layer in layers:
            for contour in layer.contours:
                assert len(contour.points) >= 4

    def test_slice_cylinder_produces_layers(self):
        """Cylinder slicing produces layers with contours."""
        cyl = _generate_cylinder({"radius": 10, "height": 20})
        layers = slice_mesh(cyl, layer_height=2.0)
        assert len(layers) >= 5
        for layer in layers:
            assert len(layer.contours) >= 1

    def test_layer_z_values_increase(self):
        """Layers are in ascending Z order."""
        box = _generate_box({"width": 10, "height": 10, "depth": 10})
        layers = slice_mesh(box, layer_height=1.0)
        for i in range(1, len(layers)):
            assert layers[i].z > layers[i - 1].z

    def test_empty_mesh(self):
        mesh = {
            "vertices": np.empty((0, 3), dtype=np.float64),
            "faces": np.empty((0, 3), dtype=np.int64),
        }
        layers = slice_mesh(mesh, layer_height=1.0)
        assert len(layers) == 0

    def test_custom_z_range(self):
        """Custom z_min/z_max limits which layers are generated."""
        box = _generate_box({"width": 20, "height": 20, "depth": 20})
        layers = slice_mesh(box, layer_height=1.0, z_min=0.0, z_max=5.0)
        for layer in layers:
            assert layer.z >= 0.0
            assert layer.z < 5.0
