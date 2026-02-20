"""Tests for binary STL exporter.

Proves: binary format correctness, file size, header, face normals,
deterministic output, error handling.
"""

import struct
import numpy as np
import pytest

from morphic.collapse.primitives import _generate_box, _generate_sphere
from morphic.collapse.stl import export_stl, read_stl_header


class TestExportSTL:
    """Binary STL file generation."""

    def test_box_file_size(self, tmp_path):
        """Binary STL size = 80 + 4 + (50 * n_triangles)."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        path = tmp_path / "box.stl"
        export_stl(box, path)

        expected_size = 80 + 4 + (50 * 12)  # 12 triangles
        assert path.stat().st_size == expected_size

    def test_header_contains_name(self, tmp_path):
        """Header embeds the solid name."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        path = tmp_path / "named.stl"
        export_stl(box, path, solid_name="test_cube")

        info = read_stl_header(path)
        assert "test_cube" in info["header"]

    def test_triangle_count_in_header(self, tmp_path):
        """Binary header reports correct triangle count."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        path = tmp_path / "count.stl"
        export_stl(box, path)

        info = read_stl_header(path)
        assert info["triangle_count"] == 12

    def test_sphere_triangle_count(self, tmp_path):
        """Sphere STL has correct triangle count."""
        sphere = _generate_sphere({"radius": 5})
        path = tmp_path / "sphere.stl"
        export_stl(sphere, path)

        info = read_stl_header(path)
        assert info["triangle_count"] == sphere["faces"].shape[0]

    def test_binary_format_not_ascii(self, tmp_path):
        """File is binary, not ASCII STL."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        path = tmp_path / "binary.stl"
        export_stl(box, path)

        with open(path, "rb") as f:
            content = f.read()
        # ASCII STL starts with "solid" and contains "facet normal"
        # Binary STL does NOT contain "facet normal" after the header
        after_header = content[84:]  # skip 80-byte header + 4-byte count
        assert b"facet normal" not in after_header

    def test_normals_are_valid(self, tmp_path):
        """Each triangle has a non-zero normal vector."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        path = tmp_path / "normals.stl"
        export_stl(box, path)

        with open(path, "rb") as f:
            f.read(80)  # header
            count = struct.unpack("<I", f.read(4))[0]
            for _ in range(count):
                nx, ny, nz = struct.unpack("<3f", f.read(12))
                f.read(36)  # 3 vertices
                f.read(2)   # attribute
                normal_len = (nx**2 + ny**2 + nz**2) ** 0.5
                assert normal_len > 0.9  # roughly unit length

    def test_creates_parent_dirs(self, tmp_path):
        """Export creates parent directories if needed."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        path = tmp_path / "sub" / "dir" / "box.stl"
        result = export_stl(box, path)
        assert result.exists()

    def test_empty_mesh_raises(self, tmp_path):
        mesh = {
            "vertices": np.empty((0, 3), dtype=np.float64),
            "faces": np.empty((0, 3), dtype=np.int64),
        }
        with pytest.raises(ValueError, match="empty"):
            export_stl(mesh, tmp_path / "empty.stl")

    def test_deterministic_output(self, tmp_path):
        """Same mesh produces identical STL files."""
        box = _generate_box({"width": 2, "height": 2, "depth": 2})
        p1 = tmp_path / "a.stl"
        p2 = tmp_path / "b.stl"
        export_stl(box, p1)
        export_stl(box, p2)
        assert p1.read_bytes() == p2.read_bytes()
