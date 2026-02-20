"""Tests for constraint log — YAML persistence and field diffing.

Proves: round-trip fidelity, diff correctness.
"""

import pytest

from morphic.constraints import ConstraintKind
from morphic.field import MorphicField
from morphic.log import diff, load, save


class TestSaveLoad:
    """YAML round-trip preserves all field state."""

    def test_round_trip_preserves_constraints(self, tmp_path):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=50, height=30, depth=10)

        path = tmp_path / "field.yaml"
        save(f, path)
        loaded = load(path)

        assert f.graph.snapshot() == loaded.graph.snapshot()
        assert len(loaded.graph.active_constraints()) == 2

    def test_round_trip_preserves_retraction(self, tmp_path):
        f = MorphicField()
        cid = f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10)
        f.retract(cid)

        path = tmp_path / "field.yaml"
        save(f, path)
        loaded = load(path)

        assert len(loaded.graph.active_constraints()) == 1
        assert loaded.graph._constraints[cid].retracted is True

    def test_round_trip_preserves_interfaces(self, tmp_path):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="cylinder")
        f.bind_interface("top", {"plane": "xy", "z": 5.0})

        path = tmp_path / "field.yaml"
        save(f, path)
        loaded = load(path)

        assert loaded.get_interface("top") == {"plane": "xy", "z": 5.0}

    def test_loaded_field_can_collapse(self, tmp_path):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=20, depth=5)

        path = tmp_path / "field.yaml"
        save(f, path)
        loaded = load(path)

        result = loaded.collapse({"type": "mesh"})
        assert result["vertices"].shape == (8, 3)
        assert result["manifold"] is True

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load(tmp_path / "nonexistent.yaml")

    def test_save_creates_parent_dirs(self, tmp_path):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        path = tmp_path / "sub" / "dir" / "field.yaml"
        save(f, path)
        assert path.exists()


class TestDiff:
    """Diff computes constraint deltas between two fields."""

    def test_added_constraint(self):
        base = MorphicField()
        base.describe(ConstraintKind.CLASS, value="box")
        a, b = base.fork()
        b.describe(ConstraintKind.DIMENSION, width=10)

        # b has one constraint that a doesn't
        deltas = diff(a, b)
        added = [d for d in deltas if d.action == "added"]
        assert len(added) == 1
        assert added[0].kind == ConstraintKind.DIMENSION

    def test_retracted_constraint(self):
        a = MorphicField()
        cid = a.describe(ConstraintKind.CLASS, value="box")
        a.describe(ConstraintKind.DIMENSION, width=10)

        # Fork then retract in b
        b, = a.fork(1)
        b.retract(cid)

        deltas = diff(a, b)
        retracted = [d for d in deltas if d.action == "retracted"]
        assert len(retracted) == 1
        assert retracted[0].constraint_id == cid

    def test_no_diff_for_identical_fields(self):
        a = MorphicField()
        a.describe(ConstraintKind.CLASS, value="box")
        b, = a.fork(1)
        deltas = diff(a, b)
        assert len(deltas) == 0

    def test_diverged_forks_show_additions(self):
        base = MorphicField()
        base.describe(ConstraintKind.CLASS, value="box")
        a, b = base.fork()
        a.describe(ConstraintKind.DIMENSION, width=10)
        b.describe(ConstraintKind.DIMENSION, width=20)

        deltas_a_to_b = diff(a, b)
        added = [d for d in deltas_a_to_b if d.action == "added"]
        assert len(added) == 1
        assert added[0].params.get("width") == 20
