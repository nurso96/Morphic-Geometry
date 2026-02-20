"""Tests for the constraint system.

Proves: immutability, retraction semantics, DAG ordering,
deterministic snapshots, and serialization round-trip.
"""

import pytest

from morphic.constraints import Constraint, ConstraintGraph, ConstraintKind, _freeze


class TestConstraintImmutability:
    """Constraints are frozen dataclasses — no mutation allowed."""

    def test_frozen_dataclass_rejects_mutation(self):
        c = Constraint(
            id="abc", timestamp=0, kind=ConstraintKind.CLASS,
            params=_freeze({"value": "box"}),
        )
        with pytest.raises(AttributeError):
            c.kind = ConstraintKind.DIMENSION  # type: ignore[misc]

    def test_frozen_dataclass_rejects_retracted_mutation(self):
        c = Constraint(
            id="abc", timestamp=0, kind=ConstraintKind.CLASS,
            params=_freeze({}),
        )
        with pytest.raises(AttributeError):
            c.retracted = True  # type: ignore[misc]

    def test_params_dict_property(self):
        c = Constraint(
            id="abc", timestamp=0, kind=ConstraintKind.DIMENSION,
            params=_freeze({"width": 50, "height": 30}),
        )
        assert c.params_dict == {"width": 50, "height": 30}


class TestConstraintGraph:
    """Core graph operations: add, retract, query."""

    def test_add_returns_unique_ids(self):
        g = ConstraintGraph()
        id1 = g.add(ConstraintKind.CLASS, {"value": "box"})
        id2 = g.add(ConstraintKind.DIMENSION, {"width": 10})
        assert id1 != id2
        assert len(id1) == 32  # uuid4 hex

    def test_active_constraints_ordered_by_timestamp(self):
        g = ConstraintGraph()
        g.add(ConstraintKind.CLASS, {"value": "cylinder"})
        g.add(ConstraintKind.DIMENSION, {"radius": 5})
        g.add(ConstraintKind.DIMENSION, {"height": 10})
        active = g.active_constraints()
        assert len(active) == 3
        assert active[0].timestamp < active[1].timestamp < active[2].timestamp

    def test_constraints_by_kind(self):
        g = ConstraintGraph()
        g.add(ConstraintKind.CLASS, {"value": "box"})
        g.add(ConstraintKind.DIMENSION, {"width": 10})
        g.add(ConstraintKind.DIMENSION, {"height": 20})
        g.add(ConstraintKind.FEATURE, {"type": "fillet"})
        dims = g.constraints_by_kind(ConstraintKind.DIMENSION)
        assert len(dims) == 2
        assert all(c.kind == ConstraintKind.DIMENSION for c in dims)


class TestRetraction:
    """Retraction is soft delete — constraint stays in history."""

    def test_retract_marks_not_deletes(self):
        g = ConstraintGraph()
        cid = g.add(ConstraintKind.CLASS, {"value": "box"})
        g.retract(cid)
        # Still in the graph's internal storage
        assert cid in g._constraints
        assert g._constraints[cid].retracted is True

    def test_retracted_excluded_from_active(self):
        g = ConstraintGraph()
        id1 = g.add(ConstraintKind.CLASS, {"value": "box"})
        id2 = g.add(ConstraintKind.DIMENSION, {"width": 10})
        g.retract(id1)
        active = g.active_constraints()
        assert len(active) == 1
        assert active[0].id == id2

    def test_retract_nonexistent_raises(self):
        g = ConstraintGraph()
        with pytest.raises(KeyError):
            g.retract("nonexistent")


class TestDependencies:
    """DAG edges and topological sort."""

    def test_depends_on_creates_edge(self):
        g = ConstraintGraph()
        parent = g.add(ConstraintKind.CLASS, {"value": "box"})
        child = g.add(ConstraintKind.DIMENSION, {"width": 10})
        g.depends_on(child, parent)
        assert parent in g._edges[child]

    def test_topological_sort_respects_deps(self):
        g = ConstraintGraph()
        cls_id = g.add(ConstraintKind.CLASS, {"value": "box"})
        dim_id = g.add(ConstraintKind.DIMENSION, {"width": 10})
        feat_id = g.add(ConstraintKind.FEATURE, {"type": "fillet"})
        g.depends_on(dim_id, cls_id)
        g.depends_on(feat_id, dim_id)
        order = g.resolve_order()
        ids = [c.id for c in order]
        assert ids.index(cls_id) < ids.index(dim_id)
        assert ids.index(dim_id) < ids.index(feat_id)

    def test_cycle_detection(self):
        g = ConstraintGraph()
        a = g.add(ConstraintKind.CLASS, {"value": "x"})
        b = g.add(ConstraintKind.CLASS, {"value": "y"})
        g.depends_on(b, a)
        with pytest.raises(ValueError, match="cycle"):
            g.depends_on(a, b)

    def test_retracted_excluded_from_resolve_order(self):
        g = ConstraintGraph()
        a = g.add(ConstraintKind.CLASS, {"value": "box"})
        b = g.add(ConstraintKind.DIMENSION, {"width": 10})
        g.depends_on(b, a)
        g.retract(a)
        order = g.resolve_order()
        assert len(order) == 1
        assert order[0].id == b


class TestSnapshot:
    """Snapshots are deterministic and hashable — used as collapse cache keys."""

    def test_snapshot_is_hashable(self):
        g = ConstraintGraph()
        g.add(ConstraintKind.CLASS, {"value": "box"})
        g.add(ConstraintKind.DIMENSION, {"width": 10})
        s = g.snapshot()
        assert isinstance(s, frozenset)
        # Can be used as dict key
        d = {s: "cached_result"}
        assert d[s] == "cached_result"

    def test_same_constraints_same_snapshot(self):
        g1 = ConstraintGraph()
        g1.add(ConstraintKind.CLASS, {"value": "box"})
        g1.add(ConstraintKind.DIMENSION, {"width": 10})

        g2 = ConstraintGraph()
        g2.add(ConstraintKind.CLASS, {"value": "box"})
        g2.add(ConstraintKind.DIMENSION, {"width": 10})

        assert g1.snapshot() == g2.snapshot()

    def test_different_constraints_different_snapshot(self):
        g1 = ConstraintGraph()
        g1.add(ConstraintKind.CLASS, {"value": "box"})

        g2 = ConstraintGraph()
        g2.add(ConstraintKind.CLASS, {"value": "cylinder"})

        assert g1.snapshot() != g2.snapshot()

    def test_retracted_not_in_snapshot(self):
        g = ConstraintGraph()
        id1 = g.add(ConstraintKind.CLASS, {"value": "box"})
        g.add(ConstraintKind.DIMENSION, {"width": 10})
        snap_before = g.snapshot()
        g.retract(id1)
        snap_after = g.snapshot()
        assert snap_before != snap_after


class TestSerialization:
    """Round-trip serialization preserves everything."""

    def test_round_trip_preserves_constraints(self):
        g = ConstraintGraph()
        g.add(ConstraintKind.CLASS, {"value": "box"})
        g.add(ConstraintKind.DIMENSION, {"width": 50, "height": 30})
        g.add(ConstraintKind.FEATURE, {"type": "fillet", "radius": 2})

        data = g.to_dict()
        g2 = ConstraintGraph.from_dict(data)

        assert len(g2.active_constraints()) == 3
        assert g.snapshot() == g2.snapshot()

    def test_round_trip_preserves_retraction(self):
        g = ConstraintGraph()
        cid = g.add(ConstraintKind.CLASS, {"value": "box"})
        g.retract(cid)

        g2 = ConstraintGraph.from_dict(g.to_dict())
        assert len(g2.active_constraints()) == 0
        assert g2._constraints[cid].retracted is True

    def test_round_trip_preserves_edges(self):
        g = ConstraintGraph()
        a = g.add(ConstraintKind.CLASS, {"value": "box"})
        b = g.add(ConstraintKind.DIMENSION, {"width": 10})
        g.depends_on(b, a)

        g2 = ConstraintGraph.from_dict(g.to_dict())
        order = g2.resolve_order()
        ids = [c.id for c in order]
        assert ids.index(a) < ids.index(b)

    def test_to_dict_is_yaml_safe(self):
        """All values should be basic Python types (str, int, float, bool, list, dict)."""
        import yaml

        g = ConstraintGraph()
        g.add(ConstraintKind.CLASS, {"value": "box"})
        g.add(ConstraintKind.DIMENSION, {"width": 50.5})
        data = g.to_dict()
        # Should not raise
        yaml_str = yaml.dump(data)
        assert isinstance(yaml_str, str)
