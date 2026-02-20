"""End-to-end pipeline tests.

Proves the full morphic geometry pipeline:
    Natural language → Parser → Field → Collapse → Mesh → STL file

This is the final integration test: English text in, binary STL out.
"""

import struct
import numpy as np
import pytest

from morphic.parser import parse
from morphic.collapse.stl import export_stl, read_stl_header
from morphic.collapse.mesh import compute_bounding_box, mesh_stats
from morphic.manifest import PROFILES, validate


class TestEndToEnd:
    """Full pipeline: text → STL."""

    def test_cube_to_stl(self, tmp_path):
        """'a 50mm cube' → valid STL file on disk."""
        # Parse
        field = parse("a 50mm cube")

        # Collapse
        mesh = field.collapse({"type": "mesh"})
        assert mesh["vertices"].shape == (8, 3)
        assert mesh["faces"].shape == (12, 3)

        # Validate dimensions
        bbox = compute_bounding_box(mesh["vertices"])
        assert np.allclose(bbox["size"], [50, 50, 50])

        # Export
        stl_path = tmp_path / "cube.stl"
        export_stl(mesh, stl_path)

        # Verify STL
        info = read_stl_header(stl_path)
        assert info["triangle_count"] == 12
        expected_size = 80 + 4 + (50 * 12)
        assert info["file_size"] == expected_size

    def test_cylinder_to_stl(self, tmp_path):
        """Cylinder description → STL."""
        field = parse("a cylinder 30mm diameter 100mm tall")
        mesh = field.collapse({"type": "mesh"})
        assert mesh["faces"].shape[0] > 0

        stl_path = tmp_path / "cylinder.stl"
        export_stl(mesh, stl_path)
        info = read_stl_header(stl_path)
        assert info["triangle_count"] == mesh["faces"].shape[0]

    def test_sphere_to_stl(self, tmp_path):
        """Sphere description → STL."""
        field = parse("a sphere with 25mm radius")
        mesh = field.collapse({"type": "mesh"})

        stl_path = tmp_path / "sphere.stl"
        export_stl(mesh, stl_path)
        info = read_stl_header(stl_path)
        assert info["triangle_count"] > 0

    def test_cube_manufacturing_validation(self):
        """Parsed cube passes FDM validation."""
        field = parse("a 50mm cube")
        mesh = field.collapse({"type": "mesh"})
        warnings = validate(mesh, PROFILES["fdm_generic"])
        errors = [w for w in warnings if w.severity == "error"]
        assert len(errors) == 0

    def test_oversized_cube_validation(self):
        """Parsed oversized cube triggers build volume warning."""
        field = parse("a 500mm cube")
        mesh = field.collapse({"type": "mesh"})
        warnings = validate(mesh, PROFILES["fdm_generic"])
        volume_errors = [w for w in warnings if w.category == "build_volume"]
        assert len(volume_errors) > 0

    def test_unit_conversion_pipeline(self):
        """'a 5cm cube' produces 50mm geometry."""
        field = parse("a 5cm cube")
        mesh = field.collapse({"type": "mesh"})
        bbox = compute_bounding_box(mesh["vertices"])
        assert np.allclose(bbox["size"], [50, 50, 50])

    def test_deterministic_pipeline(self, tmp_path):
        """Same input text produces identical STL twice."""
        p1 = tmp_path / "a.stl"
        p2 = tmp_path / "b.stl"

        for path in (p1, p2):
            field = parse("a 50mm cube")
            mesh = field.collapse({"type": "mesh"})
            export_stl(mesh, path)

        assert p1.read_bytes() == p2.read_bytes()

    def test_mesh_stats_pipeline(self):
        """Stats computed from parsed geometry are correct."""
        field = parse("a 50mm cube")
        mesh = field.collapse({"type": "mesh"})
        stats = mesh_stats(mesh["vertices"], mesh["faces"])
        assert stats["vertex_count"] == 8
        assert stats["face_count"] == 12
        # Surface area of 50mm cube = 6 * 2500 = 15000 mm²
        assert np.isclose(stats["total_area"], 15000.0)


class TestGenerativeEndToEnd:
    """Full pipeline: text with optimization → STL."""

    def test_lightweight_cube_to_stl(self, tmp_path):
        """'a lightweight 50mm cube' → valid STL file."""
        field = parse("a lightweight 50mm cube")
        mesh = field.collapse({"type": "mesh"})
        assert mesh["faces"].shape[0] > 0

        stl_path = tmp_path / "lightweight.stl"
        export_stl(mesh, stl_path)
        info = read_stl_header(stl_path)
        assert info["triangle_count"] == mesh["faces"].shape[0]

    def test_lattice_cube_to_stl(self, tmp_path):
        """'a 50mm cube with lattice' → valid STL file."""
        field = parse("a 50mm cube with lattice")
        mesh = field.collapse({"type": "mesh"})
        assert mesh["faces"].shape[0] > 0

        stl_path = tmp_path / "lattice.stl"
        export_stl(mesh, stl_path)
        info = read_stl_header(stl_path)
        assert info["triangle_count"] > 0

    def test_voronoi_cube_to_stl(self, tmp_path):
        """'a 50mm cube with voronoi' → valid STL file."""
        field = parse("a 50mm cube with voronoi")
        mesh = field.collapse({"type": "mesh"})
        assert mesh["faces"].shape[0] > 0

        stl_path = tmp_path / "voronoi.stl"
        export_stl(mesh, stl_path)
        info = read_stl_header(stl_path)
        assert info["triangle_count"] > 0

    def test_deterministic_generative_stl(self, tmp_path):
        """Same generative text produces identical STL twice."""
        p1 = tmp_path / "a.stl"
        p2 = tmp_path / "b.stl"

        for path in (p1, p2):
            field = parse("a lightweight 50mm cube")
            mesh = field.collapse({"type": "mesh"})
            export_stl(mesh, path)

        assert p1.read_bytes() == p2.read_bytes()

    def test_produces_valid_geometry(self):
        """Generative output has valid vertices and faces."""
        field = parse("a 50mm cube with voronoi 4 cells")
        mesh = field.collapse({"type": "mesh"})
        assert mesh["vertices"].ndim == 2
        assert mesh["vertices"].shape[1] == 3
        assert mesh["faces"].ndim == 2
        assert mesh["faces"].shape[1] == 3
        # All face indices reference valid vertices
        assert np.all(mesh["faces"] >= 0)
        assert np.all(mesh["faces"] < len(mesh["vertices"]))
