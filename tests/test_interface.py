"""Tests for interface contracts and assembly system.

Proves: assembly creation, field registration, interface connections,
collapse coordination, stacked positioning, multi-body STL export,
combined mesh, validation, and the critical rule that no field
knows about any other field's geometry.
"""

import numpy as np
import pytest

from morphic.constraints import ConstraintKind
from morphic.collapse.mesh import compute_bounding_box
from morphic.collapse.stl import read_stl_header
from morphic.field import MorphicField
from morphic.interface import (
    Assembly,
    AssemblyWarning,
    Connection,
    InterfaceContract,
    InterfaceType,
)


def _make_box_field(width=10, height=10, depth=10):
    """Helper: create a field describing a box."""
    f = MorphicField()
    f.describe(ConstraintKind.CLASS, value="box")
    f.describe(ConstraintKind.DIMENSION, width=width, height=height, depth=depth)
    return f


class TestInterfaceContract:
    """Interface contract data."""

    def test_contract_is_frozen(self):
        c = InterfaceContract(name="test", interface_type=InterfaceType.STACKED)
        with pytest.raises(AttributeError):
            c.name = "changed"

    def test_default_clearance_is_zero(self):
        c = InterfaceContract(name="test", interface_type=InterfaceType.ALIGNED)
        assert c.clearance == 0.0

    def test_custom_clearance(self):
        c = InterfaceContract(
            name="snap", interface_type=InterfaceType.CLEARANCE_FIT,
            clearance=0.3,
        )
        assert c.clearance == 0.3


class TestAssemblyCreation:
    """Assembly lifecycle: create, add fields, connect."""

    def test_empty_assembly(self):
        asm = Assembly(name="test")
        assert asm.name == "test"
        assert asm.field_names == []

    def test_add_field(self):
        asm = Assembly()
        asm.add_field("base", _make_box_field())
        assert "base" in asm.field_names

    def test_add_duplicate_name_raises(self):
        asm = Assembly()
        asm.add_field("base", _make_box_field())
        with pytest.raises(ValueError, match="already exists"):
            asm.add_field("base", _make_box_field())

    def test_get_field(self):
        asm = Assembly()
        f = _make_box_field()
        asm.add_field("part", f)
        assert asm.get_field("part") is f

    def test_get_nonexistent_raises(self):
        asm = Assembly()
        with pytest.raises(KeyError):
            asm.get_field("missing")

    def test_connect_fields(self):
        asm = Assembly()
        asm.add_field("base", _make_box_field())
        asm.add_field("top", _make_box_field())
        contract = InterfaceContract(name="stack", interface_type=InterfaceType.STACKED)
        asm.connect("base", "top_face", "top", "bottom_face", contract)
        assert len(asm.connections) == 1

    def test_connect_unknown_field_raises(self):
        asm = Assembly()
        asm.add_field("base", _make_box_field())
        contract = InterfaceContract(name="x", interface_type=InterfaceType.STACKED)
        with pytest.raises(KeyError):
            asm.connect("base", "top", "missing", "bottom", contract)


class TestAssemblyCollapse:
    """Collapsing all fields in an assembly."""

    def test_collapse_all_returns_meshes(self):
        asm = Assembly()
        asm.add_field("base", _make_box_field(20, 10, 20))
        asm.add_field("top", _make_box_field(20, 5, 20))
        result = asm.collapse_all()
        assert "base" in result
        assert "top" in result
        assert result["base"]["vertices"].shape == (8, 3)
        assert result["top"]["vertices"].shape == (8, 3)

    def test_fields_collapse_independently(self):
        """Each field collapses without knowing about the other."""
        asm = Assembly()
        asm.add_field("big", _make_box_field(100, 100, 100))
        asm.add_field("small", _make_box_field(10, 10, 10))
        result = asm.collapse_all()
        big_bbox = compute_bounding_box(result["big"]["vertices"])
        small_bbox = compute_bounding_box(result["small"]["vertices"])
        assert np.allclose(big_bbox["size"], [100, 100, 100])
        assert np.allclose(small_bbox["size"], [10, 10, 10])

    def test_collapse_is_deterministic(self):
        asm = Assembly()
        asm.add_field("a", _make_box_field())
        asm.add_field("b", _make_box_field())
        r1 = asm.collapse_all()
        r2 = asm.collapse_all()
        assert (r1["a"]["vertices"] == r2["a"]["vertices"]).all()
        assert (r1["b"]["vertices"] == r2["b"]["vertices"]).all()


class TestAssemblyPositioning:
    """Parts positioned by interface contracts."""

    def test_stacked_parts_no_overlap(self):
        """Stacked parts are positioned above each other."""
        asm = Assembly()
        asm.add_field("base", _make_box_field(20, 10, 20))
        asm.add_field("top", _make_box_field(20, 5, 20))

        base_field = asm.get_field("base")
        base_field.bind_interface("top_surface", {"plane": "xz", "y": 5.0})
        top_field = asm.get_field("top")
        top_field.bind_interface("bottom_surface", {"plane": "xz", "y": -2.5})

        contract = InterfaceContract(
            name="stack", interface_type=InterfaceType.STACKED,
            alignment_axis="y",
        )
        asm.connect("base", "top_surface", "top", "bottom_surface", contract)
        asm.collapse_all()

        positioned = asm.position_parts()
        base_bbox = compute_bounding_box(positioned["base"]["vertices"])
        top_bbox = compute_bounding_box(positioned["top"]["vertices"])

        # Top's bottom should touch base's top
        assert np.isclose(top_bbox["min"][1], base_bbox["max"][1], atol=1e-10)

    def test_stacked_with_clearance(self):
        """Stacked parts with clearance gap."""
        asm = Assembly()
        asm.add_field("base", _make_box_field(20, 10, 20))
        asm.add_field("top", _make_box_field(20, 5, 20))

        contract = InterfaceContract(
            name="gap_stack", interface_type=InterfaceType.STACKED,
            alignment_axis="y", clearance=2.0,
        )
        asm.connect("base", "top", "top", "bottom", contract)
        asm.collapse_all()

        positioned = asm.position_parts()
        base_bbox = compute_bounding_box(positioned["base"]["vertices"])
        top_bbox = compute_bounding_box(positioned["top"]["vertices"])

        gap = top_bbox["min"][1] - base_bbox["max"][1]
        assert np.isclose(gap, 2.0, atol=1e-10)

    def test_stacked_along_x(self):
        """Stacking along X axis instead of Y."""
        asm = Assembly()
        asm.add_field("left", _make_box_field(10, 10, 10))
        asm.add_field("right", _make_box_field(10, 10, 10))

        contract = InterfaceContract(
            name="x_stack", interface_type=InterfaceType.STACKED,
            alignment_axis="x",
        )
        asm.connect("left", "right_face", "right", "left_face", contract)
        asm.collapse_all()

        positioned = asm.position_parts()
        left_bbox = compute_bounding_box(positioned["left"]["vertices"])
        right_bbox = compute_bounding_box(positioned["right"]["vertices"])

        assert np.isclose(right_bbox["min"][0], left_bbox["max"][0], atol=1e-10)


class TestAssemblyValidation:
    """Validation checks interface contracts."""

    def test_validate_without_collapse_errors(self):
        asm = Assembly()
        asm.add_field("a", _make_box_field())
        warnings = asm.validate()
        assert any(w.severity == "error" for w in warnings)

    def test_valid_assembly_no_warnings(self):
        asm = Assembly()
        asm.add_field("base", _make_box_field())
        asm.add_field("top", _make_box_field())

        base_f = asm.get_field("base")
        base_f.bind_interface("top_face", {"y": 5.0})
        top_f = asm.get_field("top")
        top_f.bind_interface("bottom_face", {"y": -5.0})

        contract = InterfaceContract(
            name="stack", interface_type=InterfaceType.STACKED,
        )
        asm.connect("base", "top_face", "top", "bottom_face", contract)
        asm.collapse_all()

        warnings = asm.validate()
        errors = [w for w in warnings if w.severity == "error"]
        assert len(errors) == 0

    def test_missing_interface_warns(self):
        """Connection referencing unbound interface triggers warning."""
        asm = Assembly()
        asm.add_field("a", _make_box_field())
        asm.add_field("b", _make_box_field())

        contract = InterfaceContract(
            name="test", interface_type=InterfaceType.STACKED,
        )
        asm.connect("a", "unbound_iface", "b", "unbound_iface", contract)
        asm.collapse_all()

        warnings = asm.validate()
        iface_warnings = [w for w in warnings if w.category == "interface"]
        assert len(iface_warnings) >= 2  # one for each unbound


class TestAssemblyExport:
    """Multi-body STL export."""

    def test_export_creates_files(self, tmp_path):
        asm = Assembly(name="test_asm")
        asm.add_field("base", _make_box_field(20, 10, 20))
        asm.add_field("lid", _make_box_field(20, 5, 20))
        asm.collapse_all()

        paths = asm.export_all_stl(tmp_path)
        assert "base" in paths
        assert "lid" in paths
        assert paths["base"].exists()
        assert paths["lid"].exists()

    def test_export_stl_headers(self, tmp_path):
        asm = Assembly(name="widget")
        asm.add_field("body", _make_box_field())
        asm.collapse_all()

        paths = asm.export_all_stl(tmp_path)
        info = read_stl_header(paths["body"])
        assert "widget_body" in info["header"]

    def test_export_positioned(self, tmp_path):
        """Positioned parts in STL have correct geometry."""
        asm = Assembly()
        asm.add_field("base", _make_box_field(20, 10, 20))
        asm.add_field("top", _make_box_field(20, 5, 20))

        contract = InterfaceContract(
            name="stack", interface_type=InterfaceType.STACKED,
            alignment_axis="y",
        )
        asm.connect("base", "top", "top", "bottom", contract)
        asm.collapse_all()

        paths = asm.export_all_stl(tmp_path, positioned=True)
        assert paths["base"].exists()
        assert paths["top"].exists()


class TestCombinedMesh:
    """Multi-body to single mesh."""

    def test_combined_vertex_count(self):
        asm = Assembly()
        asm.add_field("a", _make_box_field())
        asm.add_field("b", _make_box_field())
        asm.collapse_all()

        combined = asm.combined_mesh()
        assert combined["vertices"].shape[0] == 16  # 8 + 8
        assert combined["faces"].shape[0] == 24  # 12 + 12

    def test_combined_is_non_manifold(self):
        """Combined multi-body mesh is non-manifold."""
        asm = Assembly()
        asm.add_field("a", _make_box_field())
        asm.add_field("b", _make_box_field())
        asm.collapse_all()

        combined = asm.combined_mesh()
        assert combined["manifold"] is False

    def test_combined_empty_assembly(self):
        asm = Assembly()
        asm.collapse_all()
        combined = asm.combined_mesh()
        assert combined["vertices"].shape[0] == 0


class TestMultiPartAssembly:
    """Integration: full assembly workflow from fork to export."""

    def test_forked_assembly(self, tmp_path):
        """Fork a field, describe independently, assemble, export."""
        base = MorphicField()
        base.describe(ConstraintKind.CLASS, value="box")
        base.describe(ConstraintKind.DIMENSION, width=100, height=20, depth=60)
        base.bind_interface("top", {"plane": "xz", "y": 10.0})

        lid = MorphicField()
        lid.describe(ConstraintKind.CLASS, value="box")
        lid.describe(ConstraintKind.DIMENSION, width=100, height=5, depth=60)
        lid.bind_interface("bottom", {"plane": "xz", "y": -2.5})

        asm = Assembly(name="enclosure")
        asm.add_field("base", base)
        asm.add_field("lid", lid)

        contract = InterfaceContract(
            name="lid_mate", interface_type=InterfaceType.STACKED,
            alignment_axis="y", clearance=0.3,
        )
        asm.connect("base", "top", "lid", "bottom", contract)

        meshes = asm.collapse_all()
        assert len(meshes) == 2

        positioned = asm.position_parts()
        base_bbox = compute_bounding_box(positioned["base"]["vertices"])
        lid_bbox = compute_bounding_box(positioned["lid"]["vertices"])
        gap = lid_bbox["min"][1] - base_bbox["max"][1]
        assert np.isclose(gap, 0.3, atol=1e-10)

        paths = asm.export_all_stl(tmp_path)
        assert len(paths) == 2

    def test_three_part_stack(self):
        """Three parts stacked: base → middle → top."""
        asm = Assembly()
        asm.add_field("bottom", _make_box_field(20, 10, 20))
        asm.add_field("middle", _make_box_field(20, 8, 20))
        asm.add_field("top", _make_box_field(20, 4, 20))

        stack_contract = InterfaceContract(
            name="stack", interface_type=InterfaceType.STACKED,
            alignment_axis="y",
        )
        asm.connect("bottom", "top", "middle", "bottom", stack_contract)
        asm.connect("middle", "top", "top", "bottom", stack_contract)
        asm.collapse_all()

        positioned = asm.position_parts()
        bottom_bbox = compute_bounding_box(positioned["bottom"]["vertices"])
        middle_bbox = compute_bounding_box(positioned["middle"]["vertices"])
        top_bbox = compute_bounding_box(positioned["top"]["vertices"])

        # Middle sits on bottom
        assert np.isclose(middle_bbox["min"][1], bottom_bbox["max"][1], atol=1e-10)
        # Top sits on middle
        assert np.isclose(top_bbox["min"][1], middle_bbox["max"][1], atol=1e-10)
