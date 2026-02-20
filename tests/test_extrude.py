"""Tests for profile extrusion and revolution.

Proves: vertex/face counts, dimensional correctness, fan triangulation,
full revolution closure, Euler characteristic where applicable.
"""

import numpy as np
import pytest

from morphic.collapse.extrude import (
    extrude_profile,
    revolve_profile,
    triangulate_polygon,
)


def _assert_euler_characteristic(vertices: np.ndarray, faces: np.ndarray) -> None:
    """Verify V - E + F = 2 for a genus-0 manifold mesh."""
    V = vertices.shape[0]
    F = faces.shape[0]
    edge_set = set()
    for tri in faces:
        for i in range(3):
            e = tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))
            edge_set.add(e)
    E = len(edge_set)
    chi = V - E + F
    assert chi == 2, f"Euler characteristic = {chi} (expected 2), V={V} E={E} F={F}"


class TestTriangulatePolygon:
    """Fan triangulation for convex polygons."""

    def test_triangle_produces_one_face(self):
        pts = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)
        faces = triangulate_polygon(pts)
        assert faces.shape == (1, 3)
        assert list(faces[0]) == [0, 1, 2]

    def test_square_produces_two_faces(self):
        pts = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
        faces = triangulate_polygon(pts)
        assert faces.shape == (2, 3)

    def test_hexagon_produces_four_faces(self):
        theta = np.linspace(0, 2 * np.pi, 6, endpoint=False)
        pts = np.column_stack([np.cos(theta), np.sin(theta)])
        faces = triangulate_polygon(pts)
        assert faces.shape == (4, 3)

    def test_too_few_vertices_raises(self):
        pts = np.array([[0, 0], [1, 0]], dtype=np.float64)
        with pytest.raises(ValueError, match="at least 3"):
            triangulate_polygon(pts)


class TestExtrudeProfile:
    """Linear extrusion of 2D profiles."""

    def test_square_extrude_is_box(self):
        """Extruding a unit square along Z should produce a box."""
        profile = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
        result = extrude_profile(profile, np.array([0, 0, 1]), 1.0)
        # 4 bottom + 4 top = 8 vertices
        assert result["vertices"].shape == (8, 3)
        # 2 bottom + 2 top + 4*2 sides = 12 faces
        assert result["faces"].shape == (12, 3)

    def test_square_extrude_manifold(self):
        profile = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
        result = extrude_profile(profile, np.array([0, 0, 1]), 1.0)
        assert result["manifold"] is True
        _assert_euler_characteristic(result["vertices"], result["faces"])

    def test_extrude_dimensions(self):
        """Extruded square along Z by distance 5 should span z=0 to z=5."""
        profile = np.array([[0, 0], [2, 0], [2, 3], [0, 3]], dtype=np.float64)
        result = extrude_profile(profile, np.array([0, 0, 1]), 5.0)
        verts = result["vertices"]
        assert np.isclose(verts[:, 2].min(), 0.0)
        assert np.isclose(verts[:, 2].max(), 5.0)
        assert np.isclose(verts[:, 0].max(), 2.0)
        assert np.isclose(verts[:, 1].max(), 3.0)

    def test_extrude_circle_approximation(self):
        """Extruding a 16-gon produces a cylinder-like mesh."""
        n = 16
        theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
        profile = np.column_stack([np.cos(theta), np.sin(theta)])
        result = extrude_profile(profile, np.array([0, 0, 1]), 10.0)
        # 16 bottom + 16 top = 32 vertices
        assert result["vertices"].shape == (32, 3)
        # 14 bottom + 14 top + 16*2 sides = 60 faces
        assert result["faces"].shape == (60, 3)
        assert result["manifold"] is True

    def test_extrude_l_shape(self):
        """Extruding an L-shaped profile produces valid geometry."""
        profile = np.array([
            [0, 0], [20, 0], [20, 5], [5, 5], [5, 20], [0, 20]
        ], dtype=np.float64)
        result = extrude_profile(profile, np.array([0, 0, 1]), 10.0)
        assert result["vertices"].shape[0] == 12  # 6 bottom + 6 top
        assert result["faces"].shape[0] > 0
        assert result["manifold"] is True

    def test_zero_direction_raises(self):
        profile = np.array([[0, 0], [1, 0], [0, 1]], dtype=np.float64)
        with pytest.raises(ValueError, match="zero-length"):
            extrude_profile(profile, np.array([0, 0, 0]), 1.0)

    def test_extrude_determinism(self):
        profile = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float64)
        r1 = extrude_profile(profile, np.array([0, 0, 1]), 5.0)
        r2 = extrude_profile(profile, np.array([0, 0, 1]), 5.0)
        assert (r1["vertices"] == r2["vertices"]).all()
        assert (r1["faces"] == r2["faces"]).all()


class TestRevolveProfile:
    """Axial revolution of 2D profiles."""

    def test_revolve_rectangle_full(self):
        """Full revolution of a rectangle produces a hollow cylinder."""
        profile = np.array([
            [3, 0], [5, 0], [5, 10], [3, 10]
        ], dtype=np.float64)
        result = revolve_profile(profile, axis="y", angle=2 * np.pi, segments=32)
        # 32 rings * 4 profile points = 128 vertices
        assert result["vertices"].shape[0] == 128
        assert result["faces"].shape[0] > 0
        assert result["manifold"] is True

    def test_revolve_full_is_closed(self):
        """Full 360° revolution produces a closed mesh."""
        profile = np.array([
            [2, 0], [4, 0], [4, 5], [2, 5]
        ], dtype=np.float64)
        result = revolve_profile(profile, axis="y", angle=2 * np.pi, segments=16)
        assert result["manifold"] is True

    def test_revolve_partial_has_caps(self):
        """Partial revolution should not be manifold."""
        profile = np.array([
            [2, 0], [4, 0], [4, 5], [2, 5]
        ], dtype=np.float64)
        result = revolve_profile(profile, axis="y", angle=np.pi, segments=16)
        assert result["manifold"] is False
        # Should have end cap faces
        assert result["faces"].shape[0] > 0

    def test_revolve_unsupported_axis_raises(self):
        profile = np.array([[1, 0], [2, 0], [2, 1]], dtype=np.float64)
        with pytest.raises(ValueError, match="Only 'y' axis"):
            revolve_profile(profile, axis="x")

    def test_revolve_radial_distance(self):
        """Revolved profile should maintain radial distances."""
        profile = np.array([
            [5, 0], [5, 10]
        ], dtype=np.float64)
        result = revolve_profile(profile, axis="y", angle=2 * np.pi, segments=32)
        radial = np.sqrt(result["vertices"][:, 0] ** 2 + result["vertices"][:, 2] ** 2)
        assert np.allclose(radial, 5.0, atol=1e-10)
