"""Tests for the Morphic Geometry HTML preview generator.

Proves that generate_preview:
    - writes an HTML file to disk
    - embeds Three.js CDN references
    - embeds vertex coordinate data inline
    - produces structurally valid HTML
    - correctly reflects vertex data for a known mesh

Preview is non-destructive: it reads collapsed geometry and encodes it
into a self-contained HTML file without modifying the original mesh or
the morphic field that produced it.
"""

import pytest

from morphic.field import MorphicField
from morphic.constraints import ConstraintKind
from morphic.preview import generate_preview


# ── Shared fixture ────────────────────────────────────────────────────────────

def _make_box_mesh() -> dict:
    """Collapse a 50mm box field into a mesh dict.

    Returns the standard morphic mesh dict with vertices, faces, manifold.
    """
    field = MorphicField()
    field.describe(ConstraintKind.CLASS, value="box")
    field.describe(ConstraintKind.DIMENSION, width=50, height=50, depth=50)
    return field.collapse({"type": "mesh"})


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestGeneratePreview:
    """generate_preview writes a well-formed, data-complete HTML file."""

    def test_generates_html_file(self, tmp_path):
        """generate_preview creates an HTML file at the given path."""
        mesh = _make_box_mesh()
        out = tmp_path / "preview.html"
        generate_preview(mesh, str(out))
        assert out.exists(), "HTML file was not created on disk"
        assert out.stat().st_size > 0, "HTML file is empty"

    def test_html_contains_threejs(self, tmp_path):
        """The HTML file references Three.js (CDN link contains 'three')."""
        mesh = _make_box_mesh()
        out = tmp_path / "preview.html"
        generate_preview(mesh, str(out))
        content = out.read_text(encoding="utf-8")
        assert "three" in content.lower(), (
            "HTML does not contain a reference to Three.js"
        )

    def test_html_contains_vertex_data(self, tmp_path):
        """The HTML file contains embedded vertex coordinate values from the mesh."""
        import numpy as np

        mesh = _make_box_mesh()
        out = tmp_path / "preview.html"
        generate_preview(mesh, str(out))
        content = out.read_text(encoding="utf-8")

        # The box has corners at ±25.0 in each axis (50mm / 2).
        # At least one of these coordinate values must appear as a literal float.
        assert "25.0" in content, (
            "Expected vertex coordinate '25.0' not found in HTML output"
        )

    def test_html_is_valid(self, tmp_path):
        """The HTML file contains both opening and closing <html> tags."""
        mesh = _make_box_mesh()
        out = tmp_path / "preview.html"
        generate_preview(mesh, str(out))
        content = out.read_text(encoding="utf-8")
        assert "<html" in content, "Missing opening <html> tag"
        assert "</html>" in content, "Missing closing </html> tag"

    def test_box_vertex_count_in_data(self, tmp_path):
        """Preview of an 8-vertex box has vertex data for all 8 vertices present."""
        mesh = _make_box_mesh()
        assert mesh["vertices"].shape == (8, 3), (
            "Fixture did not produce an 8-vertex box"
        )

        out = tmp_path / "preview.html"
        generate_preview(mesh, str(out))
        content = out.read_text(encoding="utf-8")

        # The flat vertex array has 8*3=24 values. We verify that the
        # vertexData array literal is present and non-empty.
        assert "vertexData" in content, "vertexData variable not found in HTML"

        # Count the number of distinct float values that correspond to ±25.0
        # (the only unique coordinate magnitudes in a 50mm box).
        # There are 8 vertices * 3 coords = 24 values, with 25.0 and -25.0
        # appearing 12 times each.
        count_positive = content.count("25.0")
        count_negative = content.count("-25.0")
        # At minimum the raw coordinate data must account for all corners
        assert count_positive >= 12, (
            f"Expected at least 12 occurrences of '25.0', found {count_positive}"
        )
        assert count_negative >= 12, (
            f"Expected at least 12 occurrences of '-25.0', found {count_negative}"
        )


class TestGeneratePreviewEdgeCases:
    """Edge cases and parameter handling for generate_preview."""

    def test_custom_title_appears_in_html(self, tmp_path):
        """A custom title string is embedded in the HTML output."""
        mesh = _make_box_mesh()
        out = tmp_path / "titled.html"
        generate_preview(mesh, str(out), title="My Custom Part")
        content = out.read_text(encoding="utf-8")
        assert "My Custom Part" in content, (
            "Custom title not found in HTML output"
        )

    def test_default_title_appears_in_html(self, tmp_path):
        """The default title 'Morphic Preview' appears when none is specified."""
        mesh = _make_box_mesh()
        out = tmp_path / "default_title.html"
        generate_preview(mesh, str(out))
        content = out.read_text(encoding="utf-8")
        assert "Morphic Preview" in content

    def test_creates_parent_directories(self, tmp_path):
        """generate_preview creates any missing parent directories."""
        mesh = _make_box_mesh()
        out = tmp_path / "deep" / "nested" / "dir" / "preview.html"
        generate_preview(mesh, str(out))
        assert out.exists(), "File not created — parent directories not made"

    def test_empty_mesh_raises(self, tmp_path):
        """A mesh with no vertices raises ValueError."""
        import numpy as np

        empty_mesh = {
            "vertices": np.empty((0, 3), dtype=np.float64),
            "faces": np.empty((0, 3), dtype=np.int64),
            "manifold": False,
        }
        with pytest.raises(ValueError, match="no vertices"):
            generate_preview(empty_mesh, str(tmp_path / "empty.html"))

    def test_stats_overlay_shows_vertex_count(self, tmp_path):
        """The stats overlay section references the correct vertex count."""
        mesh = _make_box_mesh()
        out = tmp_path / "stats.html"
        generate_preview(mesh, str(out))
        content = out.read_text(encoding="utf-8")
        # The box has 8 vertices — this number must appear in the overlay.
        assert ">8<" in content, (
            "Vertex count '8' not found in HTML stats overlay"
        )

    def test_stats_overlay_shows_face_count(self, tmp_path):
        """The stats overlay section references the correct face count."""
        mesh = _make_box_mesh()
        out = tmp_path / "stats_faces.html"
        generate_preview(mesh, str(out))
        content = out.read_text(encoding="utf-8")
        # The box has 12 faces.
        assert ">12<" in content, (
            "Face count '12' not found in HTML stats overlay"
        )

    def test_orbit_controls_present(self, tmp_path):
        """The HTML references OrbitControls for mouse interaction."""
        mesh = _make_box_mesh()
        out = tmp_path / "controls.html"
        generate_preview(mesh, str(out))
        content = out.read_text(encoding="utf-8")
        assert "OrbitControls" in content, (
            "OrbitControls not referenced in HTML output"
        )

    def test_output_is_deterministic(self, tmp_path):
        """Two calls with the same mesh produce byte-identical HTML files."""
        mesh = _make_box_mesh()
        out_a = tmp_path / "a.html"
        out_b = tmp_path / "b.html"
        generate_preview(mesh, str(out_a))
        generate_preview(mesh, str(out_b))
        assert out_a.read_bytes() == out_b.read_bytes(), (
            "generate_preview is not deterministic — files differ"
        )

    def test_mesh_not_modified(self, tmp_path):
        """generate_preview does not mutate the input mesh dict."""
        import numpy as np

        mesh = _make_box_mesh()
        original_vertices = mesh["vertices"].copy()
        original_faces = mesh["faces"].copy()
        original_manifold = mesh["manifold"]

        generate_preview(mesh, str(tmp_path / "nomod.html"))

        assert np.array_equal(mesh["vertices"], original_vertices), (
            "generate_preview mutated mesh['vertices']"
        )
        assert np.array_equal(mesh["faces"], original_faces), (
            "generate_preview mutated mesh['faces']"
        )
        assert mesh["manifold"] == original_manifold, (
            "generate_preview mutated mesh['manifold']"
        )

    def test_grid_helper_present(self, tmp_path):
        """The scene includes a GridHelper for spatial reference."""
        mesh = _make_box_mesh()
        out = tmp_path / "grid.html"
        generate_preview(mesh, str(out))
        content = out.read_text(encoding="utf-8")
        assert "GridHelper" in content, (
            "GridHelper not found in HTML output"
        )

    def test_dark_background_color(self, tmp_path):
        """The scene background uses the specified dark color #1a1a2e."""
        mesh = _make_box_mesh()
        out = tmp_path / "bg.html"
        generate_preview(mesh, str(out))
        content = out.read_text(encoding="utf-8")
        assert "1a1a2e" in content.lower(), (
            "Dark background color #1a1a2e not found in HTML output"
        )
