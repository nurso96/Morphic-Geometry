"""Tests for primitive collapse — mesh generation.

Proves: vertex/face counts, manifold checks, determinism,
and integration with MorphicField.collapse().
"""

import numpy as np
import pytest

from morphic.constraints import ConstraintKind
from morphic.collapse.primitives import collapse_to_mesh, _generate_box
from morphic.field import MorphicField


class TestBoxCollapse:
    """Box: 8 vertices, 12 triangular faces."""

    def test_vertex_count(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)
        result = f.collapse({"type": "mesh"})
        assert result["vertices"].shape == (8, 3)

    def test_face_count(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)
        result = f.collapse({"type": "mesh"})
        assert result["faces"].shape == (12, 3)

    def test_manifold(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)
        result = f.collapse({"type": "mesh"})
        assert result["manifold"] is True
        _assert_euler_characteristic(result["vertices"], result["faces"])

    def test_dimensions_affect_vertices(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)
        result = f.collapse({"type": "mesh"})
        verts = result["vertices"]
        # Box centered at origin: extents should be ±w/2, ±h/2, ±d/2
        assert np.isclose(verts[:, 0].max(), 5.0)   # width/2
        assert np.isclose(verts[:, 1].max(), 10.0)   # height/2
        assert np.isclose(verts[:, 2].max(), 2.5)    # depth/2

    def test_default_dimensions(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        result = f.collapse({"type": "mesh"})
        verts = result["vertices"]
        # Defaults to 1×1×1 → extents ±0.5
        assert np.isclose(verts[:, 0].max(), 0.5)

    def test_determinism(self):
        """Same constraints always produce identical mesh."""
        results = []
        for _ in range(3):
            f = MorphicField()
            f.describe(ConstraintKind.CLASS, value="box")
            f.describe(ConstraintKind.DIMENSION, width=7, height=3, depth=11)
            results.append(f.collapse({"type": "mesh"}))
        for r in results[1:]:
            assert (results[0]["vertices"] == r["vertices"]).all()
            assert (results[0]["faces"] == r["faces"]).all()


class TestCylinderCollapse:
    """Cylinder: parametric circle + barrel + caps."""

    def test_vertex_count(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="cylinder")
        f.describe(ConstraintKind.DIMENSION, radius=5, height=10)
        result = f.collapse({"type": "mesh"})
        # 32 segments default: 32 bottom + 32 top + 2 centers = 66
        assert result["vertices"].shape == (66, 3)

    def test_face_count(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="cylinder")
        f.describe(ConstraintKind.DIMENSION, radius=5, height=10)
        result = f.collapse({"type": "mesh"})
        # 32 segments: 2 barrel tris + 1 bottom cap + 1 top cap = 4 per segment
        # 4 × 32 = 128
        assert result["faces"].shape == (128, 3)

    def test_manifold(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="cylinder")
        f.describe(ConstraintKind.DIMENSION, radius=5, height=10)
        result = f.collapse({"type": "mesh"})
        assert result["manifold"] is True
        _assert_euler_characteristic(result["vertices"], result["faces"])

    def test_radius_affects_geometry(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="cylinder")
        f.describe(ConstraintKind.DIMENSION, radius=5, height=10)
        result = f.collapse({"type": "mesh"})
        verts = result["vertices"]
        # Max radial distance from Y-axis should be ~5
        radial = np.sqrt(verts[:, 0] ** 2 + verts[:, 2] ** 2)
        assert np.isclose(radial.max(), 5.0, atol=0.01)


class TestSphereCollapse:
    """Sphere: UV parameterization with pole fans."""

    def test_vertex_count(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="sphere")
        f.describe(ConstraintKind.DIMENSION, radius=5)
        result = f.collapse({"type": "mesh"})
        # 16 rings × 32 segments + 2 poles = 514
        assert result["vertices"].shape == (514, 3)

    def test_face_count(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="sphere")
        f.describe(ConstraintKind.DIMENSION, radius=5)
        result = f.collapse({"type": "mesh"})
        # North fan: 32, South fan: 32, Quad strips: 15 rings × 32 × 2 = 960
        # Total: 32 + 960 + 32 = 1024
        assert result["faces"].shape == (1024, 3)

    def test_manifold(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="sphere")
        f.describe(ConstraintKind.DIMENSION, radius=5)
        result = f.collapse({"type": "mesh"})
        assert result["manifold"] is True
        _assert_euler_characteristic(result["vertices"], result["faces"])

    def test_all_vertices_on_sphere_surface(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="sphere")
        f.describe(ConstraintKind.DIMENSION, radius=7)
        result = f.collapse({"type": "mesh"})
        distances = np.linalg.norm(result["vertices"], axis=1)
        assert np.allclose(distances, 7.0, atol=1e-10)


class TestCollapseErrors:
    """Edge cases and error handling."""

    def test_no_class_constraint_raises(self):
        f = MorphicField()
        f.describe(ConstraintKind.DIMENSION, width=10)
        with pytest.raises(ValueError, match="CLASS"):
            f.collapse({"type": "mesh"})

    def test_unknown_shape_raises(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="torus")
        with pytest.raises(ValueError, match="Unknown shape class"):
            f.collapse({"type": "mesh"})


class TestIntegration:
    """End-to-end: describe → collapse, fork → describe → collapse."""

    def test_box_from_description(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=100, height=50, depth=25)
        result = f.collapse({"type": "mesh"})
        assert result["vertices"].shape[0] == 8
        assert result["faces"].shape[0] == 12
        assert result["manifold"] is True

    def test_fork_and_describe_independently(self):
        base = MorphicField()
        base.describe(ConstraintKind.CLASS, value="box")

        bracket, housing = base.fork()
        bracket.describe(ConstraintKind.DIMENSION, width=50, height=10, depth=30)
        housing.describe(ConstraintKind.DIMENSION, width=100, height=80, depth=60)

        r_bracket = bracket.collapse({"type": "mesh"})
        r_housing = housing.collapse({"type": "mesh"})

        # Both are valid boxes but with different dimensions
        assert r_bracket["vertices"].shape == (8, 3)
        assert r_housing["vertices"].shape == (8, 3)
        # Different dimensions → different vertex positions
        assert not (r_bracket["vertices"] == r_housing["vertices"]).all()

    def test_collapse_after_retract_and_re_describe(self):
        f = MorphicField()
        cid = f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=10, depth=10)
        f.retract(cid)
        f.describe(ConstraintKind.CLASS, value="cylinder")
        f.describe(ConstraintKind.DIMENSION, radius=5)
        result = f.collapse({"type": "mesh"})
        # Should be a cylinder, not a box
        assert result["vertices"].shape[0] == 66  # 32 segments cylinder


# ─── Helpers ────────────────────────────────────────

def _assert_euler_characteristic(vertices: np.ndarray, faces: np.ndarray) -> None:
    """Verify V - E + F = 2 for a genus-0 manifold mesh.

    Counts unique edges from the face array and checks the Euler formula.
    """
    V = vertices.shape[0]
    F = faces.shape[0]

    # Collect unique edges
    edge_set = set()
    for tri in faces:
        for i in range(3):
            e = tuple(sorted((int(tri[i]), int(tri[(i + 1) % 3]))))
            edge_set.add(e)
    E = len(edge_set)

    chi = V - E + F
    assert chi == 2, f"Euler characteristic = {chi} (expected 2), V={V} E={E} F={F}"
