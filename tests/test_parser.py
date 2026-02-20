"""Tests for natural language parser.

Proves: shape extraction, unit conversion to mm, dimension parsing,
feature extraction, error handling.
"""

import numpy as np
import pytest

from morphic.constraints import ConstraintKind
from morphic.parser import parse, _to_mm


class TestUnitConversion:
    """All units convert to mm internally."""

    def test_mm_identity(self):
        assert _to_mm("50", "mm") == 50.0

    def test_cm_to_mm(self):
        assert _to_mm("5", "cm") == 50.0

    def test_meters_to_mm(self):
        assert _to_mm("1", "m") == 1000.0

    def test_inches_to_mm(self):
        assert _to_mm("1", "in") == 25.4

    def test_inches_word(self):
        assert _to_mm("2", "inches") == 50.8

    def test_feet_to_mm(self):
        assert _to_mm("1", "ft") == 304.8

    def test_no_unit_defaults_mm(self):
        assert _to_mm("50", None) == 50.0

    def test_float_value(self):
        assert _to_mm("2.5", "cm") == 25.0


class TestParseCube:
    """Cube from natural language."""

    def test_basic_cube(self):
        field = parse("a 50mm cube")
        active = field.graph.active_constraints()
        class_c = [c for c in active if c.kind == ConstraintKind.CLASS]
        dim_c = [c for c in active if c.kind == ConstraintKind.DIMENSION]
        assert class_c[0].params_dict["value"] == "box"
        dims = dim_c[0].params_dict
        assert dims["width"] == 50.0
        assert dims["height"] == 50.0
        assert dims["depth"] == 50.0

    def test_cube_cm_units(self):
        field = parse("a 5cm cube")
        dim_c = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        dims = dim_c[0].params_dict
        assert dims["width"] == 50.0  # 5cm = 50mm

    def test_cube_inch_units(self):
        field = parse("a 2in cube")
        dim_c = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        dims = dim_c[0].params_dict
        assert np.isclose(dims["width"], 50.8)  # 2in = 50.8mm

    def test_cube_collapses(self):
        """Parsed cube produces valid mesh."""
        field = parse("a 50mm cube")
        mesh = field.collapse({"type": "mesh"})
        assert mesh["vertices"].shape == (8, 3)
        assert mesh["faces"].shape == (12, 3)


class TestParseBox:
    """Box with separate dimensions."""

    def test_box_with_dimensions(self):
        field = parse("a box 30mm wide 20mm tall 10mm deep")
        dim_c = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        dims = dim_c[0].params_dict
        assert dims["width"] == 30.0
        assert dims["height"] == 20.0
        assert dims["depth"] == 10.0

    def test_box_mixed_units(self):
        field = parse("a box 3cm wide 1in tall 20mm deep")
        dim_c = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        dims = dim_c[0].params_dict
        assert dims["width"] == 30.0     # 3cm
        assert np.isclose(dims["height"], 25.4)  # 1in
        assert dims["depth"] == 20.0     # 20mm


class TestParseCylinder:
    """Cylinder from natural language."""

    def test_cylinder_diameter_height(self):
        field = parse("a cylinder 30mm diameter 100mm tall")
        dim_c = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        dims = dim_c[0].params_dict
        assert dims["radius"] == 15.0  # diameter/2
        assert dims["height"] == 100.0

    def test_cylinder_radius(self):
        field = parse("a cylinder 15mm radius 50mm tall")
        dim_c = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        dims = dim_c[0].params_dict
        assert dims["radius"] == 15.0


class TestParseSphere:
    """Sphere from natural language."""

    def test_sphere_radius(self):
        field = parse("a sphere with 25mm radius")
        class_c = field.graph.constraints_by_kind(ConstraintKind.CLASS)
        assert class_c[0].params_dict["value"] == "sphere"
        dim_c = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        dims = dim_c[0].params_dict
        assert dims["radius"] == 25.0

    def test_sphere_cm(self):
        field = parse("a sphere with 2.5cm radius")
        dim_c = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        assert dim_c[0].params_dict["radius"] == 25.0


class TestParseFeatures:
    """Feature extraction from text."""

    def test_hole_feature(self):
        field = parse("a 50mm cube with a 10mm hole on the top")
        feat_c = field.graph.constraints_by_kind(ConstraintKind.FEATURE)
        assert len(feat_c) == 1
        params = feat_c[0].params_dict
        assert params["kind"] == "hole"
        assert params["radius"] == 5.0  # 10mm diameter / 2

    def test_hole_default_face(self):
        field = parse("a 50mm cube with a 10mm hole")
        feat_c = field.graph.constraints_by_kind(ConstraintKind.FEATURE)
        params = feat_c[0].params_dict
        assert params["face"] == "top"


class TestParseOptimizations:
    """Optimization extraction from text."""

    def test_lightweight_topology(self):
        field = parse("a lightweight 50mm cube")
        opt_c = field.graph.constraints_by_kind(ConstraintKind.OPTIMIZATION)
        assert len(opt_c) == 1
        params = opt_c[0].params_dict
        assert params["kind"] == "topology"
        assert params["density"] == 0.4

    def test_topology_optimized(self):
        field = parse("a topology optimized 50mm cube")
        opt_c = field.graph.constraints_by_kind(ConstraintKind.OPTIMIZATION)
        assert len(opt_c) == 1
        assert opt_c[0].params_dict["kind"] == "topology"
        assert opt_c[0].params_dict["density"] == 0.5

    def test_lattice_basic(self):
        field = parse("a 50mm cube with lattice")
        opt_c = field.graph.constraints_by_kind(ConstraintKind.OPTIMIZATION)
        assert len(opt_c) == 1
        assert opt_c[0].params_dict["kind"] == "lattice"
        assert opt_c[0].params_dict["pattern"] == "grid"

    def test_lattice_with_cell_size(self):
        field = parse("a 50mm cube with lattice 5mm cells")
        opt_c = field.graph.constraints_by_kind(ConstraintKind.OPTIMIZATION)
        params = opt_c[0].params_dict
        assert params["kind"] == "lattice"
        assert params["cell_size"] == 5.0

    def test_bcc_lattice(self):
        field = parse("a 50mm cube with bcc lattice")
        opt_c = field.graph.constraints_by_kind(ConstraintKind.OPTIMIZATION)
        assert opt_c[0].params_dict["pattern"] == "bcc"

    def test_voronoi(self):
        field = parse("a 50mm cube with voronoi")
        opt_c = field.graph.constraints_by_kind(ConstraintKind.OPTIMIZATION)
        assert len(opt_c) == 1
        assert opt_c[0].params_dict["kind"] == "voronoi"

    def test_voronoi_with_num_cells(self):
        field = parse("a 50mm cube with voronoi 12 cells")
        opt_c = field.graph.constraints_by_kind(ConstraintKind.OPTIMIZATION)
        params = opt_c[0].params_dict
        assert params["kind"] == "voronoi"
        assert params["num_cells"] == 12

    def test_no_optimization_when_none_mentioned(self):
        field = parse("a 50mm cube")
        opt_c = field.graph.constraints_by_kind(ConstraintKind.OPTIMIZATION)
        assert len(opt_c) == 0


class TestParseErrors:
    """Error handling."""

    def test_unrecognizable_raises(self):
        with pytest.raises(ValueError, match="Could not parse"):
            parse("paint it blue")

    def test_empty_string_raises(self):
        with pytest.raises(ValueError, match="Could not parse"):
            parse("")
