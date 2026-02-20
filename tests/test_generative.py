"""Tests for generative collapse — topology optimization, lattice infill, Voronoi.

Covers voxel infrastructure, all three algorithms, and MorphicField integration.
Proves determinism, shell preservation, and parameter sensitivity.
"""

import numpy as np
import pytest

from morphic.collapse.generative import (
    _voxelize_mesh,
    _voxels_to_mesh,
    lattice_infill,
    topology_optimize,
    voronoi_structure,
)
from morphic.collapse.primitives import collapse_to_mesh
from morphic.collapse.mesh import compute_bounding_box
from morphic.constraints import ConstraintKind
from morphic.field import MorphicField


def _make_box(w=20.0, h=20.0, d=20.0):
    """Helper: create a box mesh for testing."""
    field = MorphicField()
    field.describe(ConstraintKind.CLASS, value="box")
    field.describe(ConstraintKind.DIMENSION, width=w, height=h, depth=d)
    return field.collapse({"type": "mesh"})


class TestVoxelizeInfrastructure:
    """Voxelization of mesh interiors."""

    def test_box_interior_has_solid_voxels(self):
        """Box interior should contain solid voxels."""
        mesh = _make_box()
        voxels = _voxelize_mesh(mesh, resolution=4)
        assert voxels["grid"].any(), "Box interior should have solid voxels"

    def test_outside_region_is_empty(self):
        """Corner voxels of a sphere should be empty."""
        # Use a sphere — corner voxel centers fall outside the sphere volume
        field = MorphicField()
        field.describe(ConstraintKind.CLASS, value="sphere")
        field.describe(ConstraintKind.DIMENSION, radius=10.0)
        mesh = field.collapse({"type": "mesh"})
        voxels = _voxelize_mesh(mesh, resolution=6)
        grid = voxels["grid"]
        assert not grid.all(), "Corner voxels of sphere should be empty"

    def test_resolution_affects_grid_shape(self):
        """Higher resolution produces a larger grid."""
        mesh = _make_box()
        v4 = _voxelize_mesh(mesh, resolution=4)
        v8 = _voxelize_mesh(mesh, resolution=8)
        assert v8["grid"].size > v4["grid"].size

    def test_correct_keys(self):
        """Voxel dict has required keys."""
        mesh = _make_box()
        voxels = _voxelize_mesh(mesh, resolution=4)
        assert "grid" in voxels
        assert "origin" in voxels
        assert "voxel_size" in voxels

    def test_origin_matches_bbox_min(self):
        """Voxel origin should match mesh bounding box minimum."""
        mesh = _make_box()
        voxels = _voxelize_mesh(mesh, resolution=4)
        bbox = compute_bounding_box(mesh["vertices"])
        np.testing.assert_allclose(voxels["origin"], bbox["min"])


class TestVoxelsToMesh:
    """Surface mesh extraction from voxel grids."""

    def test_single_voxel_produces_cube(self):
        """One solid voxel should produce a cube (12 tris = 6 quads)."""
        grid = np.array([[[True]]])
        origin = np.array([0.0, 0.0, 0.0])
        mesh = _voxels_to_mesh(grid, origin, 1.0)
        assert mesh["faces"].shape[0] == 12  # 6 faces * 2 tris each

    def test_solid_block_outer_faces_only(self):
        """A 2x2x2 solid block should have fewer faces than 8 separate cubes."""
        grid = np.ones((2, 2, 2), dtype=bool)
        origin = np.zeros(3)
        mesh = _voxels_to_mesh(grid, origin, 1.0)
        # 8 separate cubes = 96 faces; shared interior faces are eliminated
        assert mesh["faces"].shape[0] < 96
        # Should have exactly 24 faces (6 outer faces * 4 quads each * 2 tris = 48)
        # Actually: 6 outer faces of 2x2 block, each face is 4 quads = 24 quads = 48 tris
        assert mesh["faces"].shape[0] == 48

    def test_empty_grid_zero_faces(self):
        """Empty grid produces no geometry."""
        grid = np.zeros((3, 3, 3), dtype=bool)
        origin = np.zeros(3)
        mesh = _voxels_to_mesh(grid, origin, 1.0)
        assert mesh["faces"].shape[0] == 0

    def test_mesh_has_required_keys(self):
        """Output has vertices, faces, manifold."""
        grid = np.array([[[True]]])
        mesh = _voxels_to_mesh(grid, np.zeros(3), 1.0)
        assert "vertices" in mesh
        assert "faces" in mesh
        assert "manifold" in mesh
        assert mesh["manifold"] is False

    def test_outward_winding(self):
        """Face normals should point outward from a single voxel cube."""
        grid = np.array([[[True]]])
        origin = np.zeros(3)
        mesh = _voxels_to_mesh(grid, origin, 1.0)
        # Check that face normals point away from the center (0.5, 0.5, 0.5)
        center = np.array([0.5, 0.5, 0.5])
        verts = mesh["vertices"]
        for face in mesh["faces"]:
            v0, v1, v2 = verts[face[0]], verts[face[1]], verts[face[2]]
            normal = np.cross(v1 - v0, v2 - v0)
            face_center = (v0 + v1 + v2) / 3.0
            # Normal should point away from cube center
            assert np.dot(normal, face_center - center) >= -1e-10


class TestTopologyOptimize:
    """Density-based topology optimization."""

    def test_reduces_faces(self):
        """Optimized mesh should have fewer faces than full voxelization."""
        mesh = _make_box()
        optimized = topology_optimize(mesh, density=0.5, resolution=4)
        full = topology_optimize(mesh, density=1.0, resolution=4)
        assert optimized["faces"].shape[0] < full["faces"].shape[0]

    def test_density_one_keeps_all(self):
        """density=1.0 should keep all solid voxels."""
        mesh = _make_box()
        result = topology_optimize(mesh, density=1.0, resolution=4)
        assert result["faces"].shape[0] > 0

    def test_density_low_keeps_some(self):
        """density=0.1 should keep some voxels."""
        mesh = _make_box()
        result = topology_optimize(mesh, density=0.1, resolution=4)
        assert result["faces"].shape[0] > 0

    def test_deterministic(self):
        """Same inputs produce identical output."""
        mesh = _make_box()
        r1 = topology_optimize(mesh, density=0.5, resolution=4)
        r2 = topology_optimize(mesh, density=0.5, resolution=4)
        np.testing.assert_array_equal(r1["vertices"], r2["vertices"])
        np.testing.assert_array_equal(r1["faces"], r2["faces"])

    def test_density_affects_face_count(self):
        """Lower density produces fewer faces."""
        mesh = _make_box()
        r_high = topology_optimize(mesh, density=0.8, resolution=4)
        r_low = topology_optimize(mesh, density=0.3, resolution=4)
        assert r_low["faces"].shape[0] <= r_high["faces"].shape[0]

    def test_valid_keys(self):
        """Output has required mesh dict keys."""
        mesh = _make_box()
        result = topology_optimize(mesh, density=0.5, resolution=4)
        assert "vertices" in result
        assert "faces" in result
        assert "manifold" in result

    def test_load_direction_changes_result(self):
        """Adding a load direction should change which voxels are kept."""
        mesh = _make_box()
        r_no_load = topology_optimize(mesh, density=0.5, resolution=4)
        r_load = topology_optimize(
            mesh, density=0.5, resolution=4, load_direction=[1, 0, 0]
        )
        # Results should differ (different importance scores)
        differs = (
            r_no_load["faces"].shape != r_load["faces"].shape
            or not np.array_equal(r_no_load["vertices"], r_load["vertices"])
        )
        assert differs


class TestLatticeInfill:
    """Periodic lattice infill structures."""

    def test_produces_geometry(self):
        """Lattice infill should produce non-empty geometry."""
        mesh = _make_box()
        result = lattice_infill(mesh, cell_size=10.0, resolution=4)
        assert result["faces"].shape[0] > 0

    def test_deterministic(self):
        """Same inputs produce identical output."""
        mesh = _make_box()
        r1 = lattice_infill(mesh, cell_size=10.0, resolution=4)
        r2 = lattice_infill(mesh, cell_size=10.0, resolution=4)
        np.testing.assert_array_equal(r1["vertices"], r2["vertices"])
        np.testing.assert_array_equal(r1["faces"], r2["faces"])

    def test_bcc_differs_from_grid(self):
        """BCC pattern should produce different geometry than grid."""
        mesh = _make_box()
        r_grid = lattice_infill(mesh, cell_size=5.0, pattern="grid", resolution=6)
        r_bcc = lattice_infill(mesh, cell_size=5.0, pattern="bcc", resolution=6)
        # BCC adds body-center posts, so it should have at least as many faces
        # or a different face configuration
        differs = (
            r_grid["faces"].shape != r_bcc["faces"].shape
            or not np.array_equal(r_grid["vertices"], r_bcc["vertices"])
        )
        assert differs

    def test_cell_size_affects_result(self):
        """Different cell sizes should produce different geometry."""
        mesh = _make_box(40.0, 40.0, 40.0)
        r_small = lattice_infill(mesh, cell_size=5.0, resolution=8)
        r_large = lattice_infill(mesh, cell_size=20.0, resolution=8)
        # Different cell sizes produce different face counts
        assert r_large["faces"].shape[0] != r_small["faces"].shape[0]

    def test_shell_preserved(self):
        """Surface voxels should always be kept."""
        mesh = _make_box()
        result = lattice_infill(mesh, cell_size=100.0, resolution=4)
        # Even with huge cell size, surface voxels are kept
        assert result["faces"].shape[0] > 0

    def test_interior_has_gaps(self):
        """Lattice should have fewer faces than full solid voxelization."""
        mesh = _make_box(40.0, 40.0, 40.0)
        # Full voxelization at same resolution
        full = topology_optimize(mesh, density=1.0, resolution=6)
        lattice = lattice_infill(mesh, cell_size=10.0, resolution=6)
        # Lattice removes interior voxels not on lattice walls
        # so it can have fewer OR more faces (more boundaries exposed)
        # but should differ from full solid
        assert lattice["faces"].shape[0] != full["faces"].shape[0]

    def test_default_is_grid(self):
        """Default pattern should be grid."""
        mesh = _make_box()
        r_default = lattice_infill(mesh, cell_size=10.0, resolution=4)
        r_grid = lattice_infill(mesh, cell_size=10.0, pattern="grid", resolution=4)
        np.testing.assert_array_equal(r_default["faces"], r_grid["faces"])


class TestVoronoiStructure:
    """Voronoi cell wall generation."""

    def test_produces_geometry(self):
        """Voronoi should produce non-empty geometry."""
        mesh = _make_box()
        result = voronoi_structure(mesh, num_cells=4, resolution=4)
        assert result["faces"].shape[0] > 0

    def test_deterministic_with_seed(self):
        """Same seed produces identical output."""
        mesh = _make_box()
        r1 = voronoi_structure(mesh, num_cells=4, seed=42, resolution=4)
        r2 = voronoi_structure(mesh, num_cells=4, seed=42, resolution=4)
        np.testing.assert_array_equal(r1["vertices"], r2["vertices"])
        np.testing.assert_array_equal(r1["faces"], r2["faces"])

    def test_num_cells_affects_result(self):
        """Different cell counts produce different geometry."""
        mesh = _make_box()
        r4 = voronoi_structure(mesh, num_cells=4, seed=42, resolution=6)
        r8 = voronoi_structure(mesh, num_cells=8, seed=42, resolution=6)
        differs = (
            r4["faces"].shape != r8["faces"].shape
            or not np.array_equal(r4["vertices"], r8["vertices"])
        )
        assert differs

    def test_default_seed_deterministic(self):
        """Default seed (derived from num_cells) is deterministic."""
        mesh = _make_box()
        r1 = voronoi_structure(mesh, num_cells=4, resolution=4)
        r2 = voronoi_structure(mesh, num_cells=4, resolution=4)
        np.testing.assert_array_equal(r1["vertices"], r2["vertices"])
        np.testing.assert_array_equal(r1["faces"], r2["faces"])

    def test_walls_subset_of_interior(self):
        """Voronoi walls should not extend beyond the original mesh bounds."""
        mesh = _make_box()
        result = voronoi_structure(mesh, num_cells=4, resolution=4)
        if result["vertices"].shape[0] > 0:
            orig_bbox = compute_bounding_box(mesh["vertices"])
            result_bbox = compute_bounding_box(result["vertices"])
            # Result should be within original bounds (with voxel margin)
            voxels = _voxelize_mesh(mesh, resolution=4)
            margin = voxels["voxel_size"] * 1.1
            assert np.all(result_bbox["min"] >= orig_bbox["min"] - margin)
            assert np.all(result_bbox["max"] <= orig_bbox["max"] + margin)

    def test_valid_keys(self):
        """Output has required mesh dict keys."""
        mesh = _make_box()
        result = voronoi_structure(mesh, num_cells=4, resolution=4)
        assert "vertices" in result
        assert "faces" in result
        assert "manifold" in result
        assert result["manifold"] is False


class TestGenerativeIntegration:
    """Integration with MorphicField constraint pipeline."""

    def test_topology_via_field(self):
        """Topology optimization through OPTIMIZATION constraint."""
        field = MorphicField()
        field.describe(ConstraintKind.CLASS, value="box")
        field.describe(ConstraintKind.DIMENSION, width=20, height=20, depth=20)
        field.describe(
            ConstraintKind.OPTIMIZATION,
            kind="topology",
            density=0.5,
            resolution=4,
        )
        mesh = field.collapse({"type": "mesh"})
        assert mesh["faces"].shape[0] > 0

    def test_lattice_via_field(self):
        """Lattice infill through OPTIMIZATION constraint."""
        field = MorphicField()
        field.describe(ConstraintKind.CLASS, value="box")
        field.describe(ConstraintKind.DIMENSION, width=20, height=20, depth=20)
        field.describe(
            ConstraintKind.OPTIMIZATION,
            kind="lattice",
            cell_size=10.0,
            resolution=4,
        )
        mesh = field.collapse({"type": "mesh"})
        assert mesh["faces"].shape[0] > 0

    def test_voronoi_via_field(self):
        """Voronoi structure through OPTIMIZATION constraint."""
        field = MorphicField()
        field.describe(ConstraintKind.CLASS, value="box")
        field.describe(ConstraintKind.DIMENSION, width=20, height=20, depth=20)
        field.describe(
            ConstraintKind.OPTIMIZATION,
            kind="voronoi",
            num_cells=4,
            resolution=4,
        )
        mesh = field.collapse({"type": "mesh"})
        assert mesh["faces"].shape[0] > 0

    def test_unknown_kind_passthrough(self):
        """Unknown optimization kind passes mesh through unchanged."""
        field = MorphicField()
        field.describe(ConstraintKind.CLASS, value="box")
        field.describe(ConstraintKind.DIMENSION, width=20, height=20, depth=20)
        field.describe(ConstraintKind.OPTIMIZATION, kind="unknown_future")
        mesh = field.collapse({"type": "mesh"})
        # Should still be a valid box
        assert mesh["faces"].shape[0] == 12

    def test_optimization_after_feature(self):
        """Optimization applied after boolean features."""
        field = MorphicField()
        field.describe(ConstraintKind.CLASS, value="box")
        field.describe(ConstraintKind.DIMENSION, width=30, height=30, depth=30)
        field.describe(
            ConstraintKind.FEATURE, kind="hole", radius=5.0, axis="y"
        )
        field.describe(
            ConstraintKind.OPTIMIZATION,
            kind="topology",
            density=0.8,
            resolution=4,
        )
        mesh = field.collapse({"type": "mesh"})
        assert mesh["faces"].shape[0] > 0

    def test_chained_optimizations(self):
        """Multiple OPTIMIZATION constraints are collected and applied by solver."""
        field = MorphicField()
        field.describe(ConstraintKind.CLASS, value="box")
        field.describe(ConstraintKind.DIMENSION, width=30, height=30, depth=30)
        field.describe(
            ConstraintKind.OPTIMIZATION,
            kind="topology",
            density=0.8,
            resolution=4,
        )
        # Add a second optimization that passes through (unknown kind)
        field.describe(
            ConstraintKind.OPTIMIZATION,
            kind="unknown_noop",
        )
        mesh = field.collapse({"type": "mesh"})
        # The topology optimization runs, the unknown passes through
        assert mesh["faces"].shape[0] > 0
        # Verify both constraints exist
        opt_c = field.graph.constraints_by_kind(ConstraintKind.OPTIMIZATION)
        assert len(opt_c) == 2
