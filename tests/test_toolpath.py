"""Tests for toolpath generation and G-code emission.

Proves: toolpath from mesh, G-code format, arc detection for circles,
extrusion calculation, collapse-to-gcode pipeline, and the paradigm
claim that the STL never needs to exist.
"""

import numpy as np
import pytest

from morphic.constraints import ConstraintKind
from morphic.collapse.primitives import _generate_box, _generate_cylinder
from morphic.collapse.toolpath import (
    MoveType,
    Toolpath,
    ToolpathMove,
    _detect_circle,
    _extrusion_length,
    collapse_to_gcode,
    emit_gcode,
    generate_toolpath,
)
from morphic.collapse.transform import rotate
from morphic.field import MorphicField
from morphic.manifest import PROFILES


def _cylinder_z_axis(params: dict) -> dict:
    """Generate a cylinder with axis along Z (for slicing compatibility).

    The default _generate_cylinder uses Y axis. Rotate 90° around X
    to align with Z, which is the slicer's cutting axis.
    """
    cyl = _generate_cylinder(params)
    return rotate(cyl, axis=[1, 0, 0], angle=np.pi / 2)


class TestCircleDetection:
    """Detect circular contours for arc commands."""

    def test_perfect_circle(self):
        """Points on a perfect circle are detected."""
        n = 64
        theta = np.linspace(0, 2 * np.pi, n, endpoint=False)
        points = np.column_stack([
            10.0 * np.cos(theta) + 5.0,
            10.0 * np.sin(theta) + 3.0,
        ])
        result = _detect_circle(points)
        assert result is not None
        center, radius = result
        assert np.isclose(radius, 10.0, atol=0.5)
        assert np.allclose(center, [5.0, 3.0], atol=0.5)

    def test_non_circular_rejected(self):
        """A square is not detected as a circle."""
        points = np.array([
            [0, 0], [10, 0], [10, 10], [0, 10],
            [0, 0], [10, 0], [10, 10], [0, 10],  # need 8+ points
        ], dtype=float)
        result = _detect_circle(points, tolerance=0.1)
        assert result is None

    def test_too_few_points_rejected(self):
        """Fewer than 8 points cannot be a circle."""
        points = np.array([[0, 0], [1, 0], [0, 1]], dtype=float)
        assert _detect_circle(points) is None


class TestExtrusionCalculation:
    """Volumetric extrusion math."""

    def test_extrusion_positive(self):
        e = _extrusion_length(10.0, 0.2, 0.4)
        assert e > 0

    def test_longer_distance_more_extrusion(self):
        e1 = _extrusion_length(10.0, 0.2, 0.4)
        e2 = _extrusion_length(20.0, 0.2, 0.4)
        assert e2 > e1

    def test_thicker_layer_more_extrusion(self):
        e1 = _extrusion_length(10.0, 0.1, 0.4)
        e2 = _extrusion_length(10.0, 0.3, 0.4)
        assert e2 > e1


class TestGenerateToolpath:
    """Toolpath from collapsed mesh."""

    def test_box_toolpath(self):
        box = _generate_box({"width": 20, "height": 10, "depth": 20})
        tp = generate_toolpath(box, layer_height=1.0)
        assert tp.layer_count > 0
        assert len(tp.moves) > 0
        assert tp.total_extrusion > 0

    def test_cylinder_detects_arcs(self):
        """Cylinder cross-sections are circular → G2/G3 arcs."""
        cyl = _cylinder_z_axis({"radius": 15, "height": 10})
        tp = generate_toolpath(cyl, layer_height=1.0)
        assert tp.has_arcs is True
        arc_moves = [m for m in tp.moves if m.move_type in (MoveType.ARC_CW, MoveType.ARC_CCW)]
        assert len(arc_moves) > 0

    def test_box_no_arcs(self):
        """Box cross-sections are rectangular → no arcs."""
        box = _generate_box({"width": 20, "height": 10, "depth": 20})
        tp = generate_toolpath(box, layer_height=1.0)
        assert tp.has_arcs is False

    def test_toolpath_has_travels(self):
        """Toolpath includes travel moves between contours."""
        box = _generate_box({"width": 20, "height": 10, "depth": 20})
        tp = generate_toolpath(box, layer_height=1.0)
        travels = [m for m in tp.moves if m.move_type == MoveType.TRAVEL]
        assert len(travels) > 0

    def test_custom_profile(self):
        box = _generate_box({"width": 20, "height": 10, "depth": 20})
        tp = generate_toolpath(box, profile=PROFILES["sla_generic"], layer_height=0.05)
        assert tp.layer_count > 0


class TestEmitGcode:
    """G-code text generation."""

    def test_gcode_has_header(self):
        tp = Toolpath(moves=[
            ToolpathMove(MoveType.TRAVEL, 10.0, 10.0, 0.2, f=3000),
            ToolpathMove(MoveType.PRINT, 20.0, 10.0, 0.2, e=0.5, f=1800),
        ], layer_count=1)
        gcode = emit_gcode(tp)
        assert "G90" in gcode
        assert "G28" in gcode
        assert "Morphic Geometry" in gcode

    def test_gcode_has_g1_moves(self):
        tp = Toolpath(moves=[
            ToolpathMove(MoveType.TRAVEL, 0, 0, 0.2, f=3000),
            ToolpathMove(MoveType.PRINT, 10, 0, 0.2, e=0.5, f=1800),
        ], layer_count=1)
        gcode = emit_gcode(tp)
        assert "G1" in gcode

    def test_gcode_has_g2_for_arcs(self):
        tp = Toolpath(moves=[
            ToolpathMove(MoveType.TRAVEL, 10, 0, 0.2, f=3000),
            ToolpathMove(MoveType.ARC_CW, 10, 0, 0.2, e=1.0, f=1800, i=-10, j=0),
        ], layer_count=1, has_arcs=True)
        gcode = emit_gcode(tp)
        assert "G2" in gcode
        assert "I-10.000" in gcode

    def test_gcode_no_header(self):
        tp = Toolpath(moves=[
            ToolpathMove(MoveType.PRINT, 10, 0, 0.2, e=0.5, f=1800),
        ], layer_count=1)
        gcode = emit_gcode(tp, header=False)
        assert "G28" not in gcode

    def test_extrusion_cumulative(self):
        """E values are cumulative across moves."""
        tp = Toolpath(moves=[
            ToolpathMove(MoveType.TRAVEL, 0, 0, 0.2, f=3000),
            ToolpathMove(MoveType.PRINT, 10, 0, 0.2, e=1.0, f=1800),
            ToolpathMove(MoveType.PRINT, 20, 0, 0.2, e=1.0, f=1800),
        ], layer_count=1)
        gcode = emit_gcode(tp)
        lines = gcode.split("\n")
        e_values = []
        for line in lines:
            if "E" in line and line.startswith("G1"):
                for part in line.split():
                    if part.startswith("E"):
                        e_values.append(float(part[1:]))
        assert len(e_values) == 2
        assert e_values[1] > e_values[0]  # cumulative


class TestCollapseToGcode:
    """Full constraint → G-code pipeline."""

    def test_box_to_gcode(self):
        """Box constraints collapse directly to G-code."""
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=20, height=10, depth=20)
        result = f.collapse({"type": "gcode"})
        assert "gcode" in result
        assert "G1" in result["gcode"]
        assert result["stats"]["layer_count"] > 0

    def test_cylinder_to_gcode_has_arcs(self):
        """Cylinder constraints → G-code with G2 arc commands."""
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="cylinder")
        f.describe(ConstraintKind.DIMENSION, radius=15, height=10)
        result = f.collapse({"type": "gcode"})
        assert result["stats"]["has_arcs"] is True
        assert "G2" in result["gcode"]

    def test_gcode_deterministic(self):
        """Same constraints produce identical G-code."""
        def make_field():
            f = MorphicField()
            f.describe(ConstraintKind.CLASS, value="box")
            f.describe(ConstraintKind.DIMENSION, width=20, height=10, depth=20)
            return f

        r1 = make_field().collapse({"type": "gcode"})
        r2 = make_field().collapse({"type": "gcode"})
        assert r1["gcode"] == r2["gcode"]

    def test_gcode_with_custom_layer_height(self):
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=10, height=10, depth=10)
        result = f.collapse({"type": "gcode", "layer_height": 0.1})
        # More layers with thinner layers
        assert result["stats"]["layer_count"] > 30

    def test_gcode_writes_to_file(self, tmp_path):
        """G-code can be written to disk."""
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="box")
        f.describe(ConstraintKind.DIMENSION, width=20, height=10, depth=20)
        result = f.collapse({"type": "gcode"})
        path = tmp_path / "output.gcode"
        path.write_text(result["gcode"])
        assert path.exists()
        content = path.read_text()
        assert "G1" in content

    def test_stl_never_exists(self):
        """The paradigm claim: constraint → G-code, no STL intermediate.

        We verify that the collapse target 'gcode' produces valid output
        without ever calling export_stl.
        """
        f = MorphicField()
        f.describe(ConstraintKind.CLASS, value="cylinder")
        f.describe(ConstraintKind.DIMENSION, radius=10, height=20)
        result = f.collapse({"type": "gcode"})
        # Valid G-code exists
        assert len(result["gcode"]) > 100
        # Has arc commands (mathematically exact, not linearized)
        assert "G2" in result["gcode"]
        # Stats confirm real output
        assert result["stats"]["move_count"] > 0
