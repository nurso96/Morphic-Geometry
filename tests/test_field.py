"""Tests for MorphicField.

Proves: state transitions, fork independence, collapse determinism,
interface binding, and the VOID→CONSTRAINED→COLLAPSED lifecycle.
"""

import pytest

from morphic.constraints import ConstraintKind
from morphic.field import FieldState, MorphicField


class TestFieldState:
    """State machine: VOID → CONSTRAINED → COLLAPSED."""

    def test_empty_field_is_void(self):
        f = MorphicField()
        assert f.state == FieldState.VOID

    def test_describe_moves_to_constrained(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        assert f.state == FieldState.CONSTRAINED

    def test_collapse_moves_to_collapsed(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)
        f.collapse({"type": "mesh"})
        assert f.state == FieldState.COLLAPSED

    def test_describe_after_collapse_returns_to_constrained(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)
        f.collapse({"type": "mesh"})
        assert f.state == FieldState.COLLAPSED
        f.describe(ConstraintKind.FEATURE, type="fillet")
        assert f.state == FieldState.CONSTRAINED

    def test_retract_all_returns_to_void(self):
        f = MorphicField()
        cid = f.describe(ConstraintKind.CLASS, value="box")
        assert f.state == FieldState.CONSTRAINED
        f.retract(cid)
        assert f.state == FieldState.VOID

    def test_collapse_void_raises(self):
        f = MorphicField()
        with pytest.raises(ValueError, match="VOID"):
            f.collapse({"type": "mesh"})

    def test_collapse_unknown_target_raises(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        with pytest.raises(ValueError, match="Unknown collapse target"):
            f.collapse({"type": "brep"})


class TestDescribeAndRetract:
    """The describe/retract API wraps the constraint graph."""

    def test_describe_returns_id(self):
        f = MorphicField()
        cid = f.describe(ConstraintKind.CLASS, value="cylinder")
        assert isinstance(cid, str)
        assert len(cid) == 32

    def test_describe_adds_to_graph(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10)
        assert len(f.graph.active_constraints()) == 2

    def test_retract_removes_from_active(self):
        f = MorphicField()
        cid = f.describe(ConstraintKind.CLASS, value="box")
        f.retract(cid)
        assert len(f.graph.active_constraints()) == 0

    def test_retract_nonexistent_raises(self):
        f = MorphicField()
        with pytest.raises(KeyError):
            f.retract("nonexistent_id")


class TestFork:
    """Fork creates independent copies sharing history up to fork point."""

    def test_fork_returns_n_fields(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        forks = f.fork(3)
        assert len(forks) == 3
        assert all(isinstance(ff, MorphicField) for ff in forks)

    def test_fork_default_two(self):
        f = MorphicField()
        forks = f.fork()
        assert len(forks) == 2

    def test_forks_share_history(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10)
        a, b = f.fork()
        assert a.graph.snapshot() == b.graph.snapshot()

    def test_forks_diverge_independently(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        a, b = f.fork()
        a.describe(ConstraintKind.DIMENSION, width=50)
        b.describe(ConstraintKind.DIMENSION, width=100)
        assert a.graph.snapshot() != b.graph.snapshot()

    def test_fork_does_not_affect_original(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        snap_before = f.graph.snapshot()
        a, b = f.fork()
        a.describe(ConstraintKind.DIMENSION, width=50)
        assert f.graph.snapshot() == snap_before


class TestCollapseDeterminism:
    """Same constraints + same target = same geometry. Always."""

    def test_double_collapse_identical(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)
        r1 = f.collapse({"type": "mesh"})
        # Invalidate cache by creating a new field with same constraints
        g = MorphicField()
        g.describe(ConstraintKind.CLASS, value="box")
        g.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)
        r2 = g.collapse({"type": "mesh"})
        assert (r1["vertices"] == r2["vertices"]).all()
        assert (r1["faces"] == r2["faces"]).all()

    def test_cached_collapse_returns_same_object(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)
        r1 = f.collapse({"type": "mesh"})
        r2 = f.collapse({"type": "mesh"})
        assert r1 is r2  # literally the same dict — cache hit


class TestInterface:
    """Interface contracts connect forked fields."""

    def test_bind_interface(self):
        f = MorphicField()
        f.bind_interface("top_surface", {"plane": "xy", "z": 10.0})
        assert f.get_interface("top_surface") == {"plane": "xy", "z": 10.0}

    def test_interface_adds_constraint(self):
        f = MorphicField()
        f.bind_interface("bolt_pattern", {"type": "circle", "n": 6})
        ifaces = f.graph.constraints_by_kind(ConstraintKind.INTERFACE)
        assert len(ifaces) == 1
        assert ifaces[0].params_dict["name"] == "bolt_pattern"

    def test_interface_survives_fork(self):
        f = MorphicField()
        f.bind_interface("mating", {"clearance": 0.1})
        a, b = f.fork()
        assert a.get_interface("mating") == {"clearance": 0.1}
        assert b.get_interface("mating") == {"clearance": 0.1}

    def test_get_nonexistent_interface_returns_none(self):
        f = MorphicField()
        assert f.get_interface("does_not_exist") is None
