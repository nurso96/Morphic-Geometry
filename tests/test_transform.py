"""Tests for mesh transformations.

Proves: translate, rotate, mirror, scale produce correct geometry
without modifying the input mesh.
"""

import numpy as np
import pytest

from morphic.collapse.primitives import _generate_box
from morphic.collapse.mesh import compute_bounding_box
from morphic.collapse.transform import mirror, rotate, scale, translate


class TestTranslate:
    """Vertex offset by vector."""

    def test_translate_moves_bbox(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = translate(box, np.array([10.0, 0.0, 0.0]))
        bbox = compute_bounding_box(result["vertices"])
        assert np.allclose(bbox["min"], [9, -1, -1])
        assert np.allclose(bbox["max"], [11, 1, 1])

    def test_translate_preserves_size(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = translate(box, np.array([5.0, 5.0, 5.0]))
        bbox = compute_bounding_box(result["vertices"])
        assert np.allclose(bbox["size"], [2, 2, 2])

    def test_translate_does_not_modify_input(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        verts_before = box["vertices"].copy()
        translate(box, np.array([10.0, 0.0, 0.0]))
        assert (box["vertices"] == verts_before).all()

    def test_translate_preserves_face_count(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = translate(box, np.array([1.0, 2.0, 3.0]))
        assert result["faces"].shape == box["faces"].shape

    def test_translate_preserves_manifold(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = translate(box, np.array([1.0, 0.0, 0.0]))
        assert result["manifold"] is True


class TestRotate:
    """Rotation around arbitrary axis."""

    def test_rotate_90_around_z(self):
        """90-degree rotation around Z swaps X and Y."""
        box = _generate_box({"width": 4, "height": 2, "depth": 2})
        result = rotate(box, np.array([0, 0, 1]), np.pi / 2)
        bbox = compute_bounding_box(result["vertices"])
        # Width (X=4) becomes Y, Height (Y=2) becomes X
        assert np.allclose(bbox["size"], [2, 4, 2], atol=1e-10)

    def test_rotate_360_is_identity(self):
        """Full rotation returns to original position."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = rotate(box, np.array([1, 0, 0]), 2 * np.pi)
        assert np.allclose(result["vertices"], box["vertices"], atol=1e-10)

    def test_rotate_around_offset_origin(self):
        """Rotation around a non-origin point."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        # Rotate 180 around Y-axis at point (5,0,0)
        result = rotate(
            box, np.array([0, 1, 0]), np.pi,
            origin=np.array([5.0, 0.0, 0.0])
        )
        bbox = compute_bounding_box(result["vertices"])
        # Box centered at origin → after 180° around (5,0,0) → centered at (10,0,0)
        assert np.allclose(bbox["min"] + bbox["max"], [20, 0, 0], atol=1e-10)

    def test_rotate_does_not_modify_input(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        verts_before = box["vertices"].copy()
        rotate(box, np.array([0, 0, 1]), np.pi / 4)
        assert (box["vertices"] == verts_before).all()


class TestMirror:
    """Reflection across a plane."""

    def test_mirror_x(self):
        """Mirror across YZ plane (normal=X)."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        offset_box = translate(box, np.array([5.0, 0.0, 0.0]))
        result = mirror(offset_box, np.array([1, 0, 0]))
        bbox = compute_bounding_box(result["vertices"])
        # Was at x=[4,6], now at x=[-6,-4]
        assert np.allclose(bbox["min"][0], -6.0)
        assert np.allclose(bbox["max"][0], -4.0)

    def test_mirror_reverses_winding(self):
        """Mirror reverses face winding for correct normals."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = mirror(box, np.array([1, 0, 0]))
        # The first face's winding order should be reversed
        assert not np.array_equal(box["faces"][0], result["faces"][0])
        # Reversed means columns are flipped
        assert np.array_equal(box["faces"][0][::-1], result["faces"][0])

    def test_mirror_preserves_size(self):
        box = _generate_box({"width": 2, "height": 4, "depth": 6})
        result = mirror(box, np.array([0, 1, 0]))
        bbox = compute_bounding_box(result["vertices"])
        assert np.allclose(bbox["size"], [2, 4, 6])

    def test_mirror_across_offset_plane(self):
        """Mirror across plane not through origin."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = mirror(box, np.array([1, 0, 0]), np.array([5.0, 0.0, 0.0]))
        bbox = compute_bounding_box(result["vertices"])
        # Original at [-1,1], mirrored across x=5 → [9,11]
        assert np.allclose(bbox["min"][0], 9.0)
        assert np.allclose(bbox["max"][0], 11.0)


class TestScale:
    """Uniform and non-uniform scaling."""

    def test_uniform_scale(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = scale(box, 3.0)
        bbox = compute_bounding_box(result["vertices"])
        assert np.allclose(bbox["size"], [6, 6, 6])

    def test_non_uniform_scale(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = scale(box, np.array([1.0, 2.0, 3.0]))
        bbox = compute_bounding_box(result["vertices"])
        assert np.allclose(bbox["size"], [2, 4, 6])

    def test_scale_around_origin(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = scale(box, 2.0, origin=np.array([0.0, 0.0, 0.0]))
        bbox = compute_bounding_box(result["vertices"])
        assert np.allclose(bbox["size"], [4, 4, 4])

    def test_uniform_positive_preserves_manifold(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = scale(box, 2.0)
        assert result["manifold"] is True

    def test_non_uniform_breaks_manifold(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        result = scale(box, np.array([1.0, 2.0, 3.0]))
        assert result["manifold"] is False

    def test_scale_does_not_modify_input(self):
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        verts_before = box["vertices"].copy()
        scale(box, 5.0)
        assert (box["vertices"] == verts_before).all()
