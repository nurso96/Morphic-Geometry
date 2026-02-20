"""Tests for the constraint solver — the full collapse pipeline.

Proves: CLASS→DIMENSION→FEATURE→MODIFIER resolution, boolean feature
application, extrude-class handling, and end-to-end integration
through MorphicField.collapse().
"""

import numpy as np
import pytest

from morphic.constraints import ConstraintKind
from morphic.field import MorphicField


class TestBasicSolver:
    """Solver handles basic primitives (regression against Phase 1)."""

    def test_box_still_works(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)
        result = f.collapse({"type": "mesh"})
        assert result["vertices"].shape == (8, 3)
        assert result["faces"].shape == (12, 3)

    def test_cylinder_still_works(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="cylinder")
        f.describe(ConstraintKind.DIMENSION, radius=5, height=10)
        result = f.collapse({"type": "mesh"})
        assert result["vertices"].shape == (66, 3)

    def test_sphere_still_works(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="sphere")
        f.describe(ConstraintKind.DIMENSION, radius=5)
        result = f.collapse({"type": "mesh"})
        assert result["vertices"].shape == (514, 3)


class TestFeatureHole:
    """FEATURE kind='hole' subtracts a cylinder from the body."""

    def test_box_with_hole(self):
        """A box with a hole through it — the 'hello world' of boolean CAD."""
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=50, height=50, depth=50)
        f.describe(ConstraintKind.FEATURE, kind="hole", axis="z", radius=5, depth=50)
        result = f.collapse({"type": "mesh"})
        # Should have more geometry than a plain box
        assert result["vertices"].shape[0] > 8
        assert result["faces"].shape[0] > 12

    def test_hole_removes_faces(self):
        """The hole should remove some box faces and add cylinder cavity faces."""
        f_plain = MorphicField()
        f_plain.describe(ConstraintKind.CLASS, value="box")
        f_plain.describe(ConstraintKind.DIMENSION, width=50, height=50, depth=50)
        plain_result = f_plain.collapse({"type": "mesh"})

        f_hole = MorphicField()
        f_hole.describe(ConstraintKind.CLASS, value="box")
        f_hole.describe(ConstraintKind.DIMENSION, width=50, height=50, depth=50)
        f_hole.describe(ConstraintKind.FEATURE, kind="hole", axis="z", radius=5, depth=50)
        hole_result = f_hole.collapse({"type": "mesh"})

        # Face count should differ — some removed, some added
        assert hole_result["faces"].shape[0] != plain_result["faces"].shape[0]

    def test_hole_is_deterministic(self):
        results = []
        for _ in range(3):
            f = MorphicField()
            f.describe(ConstraintKind.CLASS, value="box")
            f.describe(ConstraintKind.DIMENSION, width=50, height=50, depth=50)
            f.describe(ConstraintKind.FEATURE, kind="hole", axis="z", radius=5, depth=50)
            results.append(f.collapse({"type": "mesh"}))
        for r in results[1:]:
            assert (results[0]["vertices"] == r["vertices"]).all()
            assert (results[0]["faces"] == r["faces"]).all()


class TestFeatureBoss:
    """FEATURE kind='boss' unions a cylinder onto a face."""

    def test_box_with_boss(self):
        """A box with a cylindrical boss added on top."""
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=50, height=20, depth=50)
        f.describe(ConstraintKind.FEATURE, kind="boss", face="top", radius=10, height=15)
        result = f.collapse({"type": "mesh"})
        # More vertices than a plain box (box + cylinder)
        assert result["vertices"].shape[0] > 8

    def test_boss_position_is_above_box(self):
        """Boss on 'top' face should extend above the box's top surface."""
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=50, height=20, depth=50)
        f.describe(ConstraintKind.FEATURE, kind="boss", face="top", radius=10, height=15)
        result = f.collapse({"type": "mesh"})
        # Box top is at y=10 (height/2), boss extends 15 above
        # Boss center at y=10+7.5=17.5, top at y=10+15=25
        assert result["vertices"][:, 1].max() > 10  # extends above box


class TestFeatureSlot:
    """FEATURE kind='slot' subtracts a box from the body."""

    def test_box_with_slot(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=50, height=50, depth=50)
        f.describe(ConstraintKind.FEATURE, kind="slot", width=10, height=10, depth=50)
        result = f.collapse({"type": "mesh"})
        # Should produce geometry (some faces removed/added)
        assert result["faces"].shape[0] > 0


class TestExtrudeClass:
    """CLASS value='extrude' uses profile extrusion."""

    def test_extruded_profile(self):
        """Extrude an L-shaped profile into a bracket."""
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="extrude")
        f.describe(ConstraintKind.DIMENSION,
            profile=[[0, 0], [20, 0], [20, 5], [5, 5], [5, 20], [0, 20]],
            direction=[0, 0, 1],
            distance=10)
        result = f.collapse({"type": "mesh"})
        assert result["vertices"].shape[0] > 0
        assert result["faces"].shape[0] > 0

    def test_extruded_square(self):
        """Extruding a square profile produces a box-like mesh."""
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="extrude")
        f.describe(ConstraintKind.DIMENSION,
            profile=[[0, 0], [10, 0], [10, 10], [0, 10]],
            direction=[0, 0, 1],
            distance=5)
        result = f.collapse({"type": "mesh"})
        assert result["vertices"].shape == (8, 3)
        assert result["faces"].shape == (12, 3)
        assert result["manifold"] is True

    def test_extrude_without_profile_raises(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="extrude")
        f.describe(ConstraintKind.DIMENSION, direction=[0, 0, 1], distance=5)
        with pytest.raises(ValueError, match="profile"):
            f.collapse({"type": "mesh"})


class TestFilletStub:
    """Fillet is a Phase 3 stub — should pass through without error."""

    def test_fillet_passes_through(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=10, depth=10)
        f.describe(ConstraintKind.FEATURE, kind="fillet", radius=2)
        result = f.collapse({"type": "mesh"})
        # Should produce a plain box (fillet is no-op in Phase 2)
        assert result["vertices"].shape == (8, 3)
        assert result["faces"].shape == (12, 3)


class TestModifierStubs:
    """Modifier stubs (shell) pass through without error."""

    def test_shell_passes_through(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=10, depth=10)
        f.describe(ConstraintKind.MODIFIER, kind="shell", thickness=2)
        result = f.collapse({"type": "mesh"})
        assert result["vertices"].shape == (8, 3)


class TestSolverIntegration:
    """End-to-end integration through MorphicField."""

    def test_fork_and_add_features(self):
        """Fork a base box, add different features to each fork."""
        base = MorphicField()
        base.describe(ConstraintKind.CLASS, value="box")
        base.describe(ConstraintKind.DIMENSION, width=50, height=50, depth=50)

        drilled, bossed = base.fork()
        drilled.describe(ConstraintKind.FEATURE, kind="hole", axis="z", radius=5, depth=50)
        bossed.describe(ConstraintKind.FEATURE, kind="boss", face="top", radius=10, height=15)

        r_drilled = drilled.collapse({"type": "mesh"})
        r_bossed = bossed.collapse({"type": "mesh"})

        # Both should produce valid geometry, but different
        assert r_drilled["faces"].shape[0] > 0
        assert r_bossed["faces"].shape[0] > 0
        assert r_drilled["faces"].shape[0] != r_bossed["faces"].shape[0]

    def test_multiple_features(self):
        """Multiple features applied sequentially."""
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=100, height=50, depth=100)
        f.describe(ConstraintKind.FEATURE, kind="hole", axis="z", radius=10, depth=100)
        f.describe(ConstraintKind.FEATURE, kind="boss", face="top", radius=5, height=20)
        result = f.collapse({"type": "mesh"})
        assert result["faces"].shape[0] > 12
