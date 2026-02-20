"""Tests for manufacturing manifest and validation.

Proves: printer profile creation, build volume validation, feature size
warnings, non-manifold warnings, backward constraint propagation,
and the critical rule: validation NEVER modifies geometry.
"""

import numpy as np
import pytest

from morphic.collapse.primitives import _generate_box, _generate_sphere
from morphic.manifest import (
    PROFILES,
    ManufacturingWarning,
    PrinterProfile,
    propagate_constraints,
    validate,
)


class TestPrinterProfile:
    """Printer profile data."""

    def test_fdm_generic_exists(self):
        assert "fdm_generic" in PROFILES

    def test_sla_generic_exists(self):
        assert "sla_generic" in PROFILES

    def test_profile_is_frozen(self):
        profile = PROFILES["fdm_generic"]
        with pytest.raises(AttributeError):
            profile.name = "modified"

    def test_custom_profile(self):
        p = PrinterProfile(
            name="Tiny",
            build_volume=(50.0, 50.0, 50.0),
            min_feature_size=0.2,
            min_wall_thickness=0.4,
        )
        assert p.build_volume == (50.0, 50.0, 50.0)


class TestValidation:
    """Manufacturing validation returns warnings, never modifies."""

    def test_small_box_passes_fdm(self):
        """A 50mm cube fits in any FDM printer."""
        box = _generate_box({"width": 50, "height": 50, "depth": 50})
        warnings = validate(box, PROFILES["fdm_generic"])
        errors = [w for w in warnings if w.severity == "error"]
        assert len(errors) == 0

    def test_oversized_box_warns(self):
        """A 500mm cube exceeds generic FDM build volume."""
        box = _generate_box({"width": 500, "height": 500, "depth": 500})
        warnings = validate(box, PROFILES["fdm_generic"])
        volume_errors = [w for w in warnings if w.category == "build_volume"]
        assert len(volume_errors) > 0
        assert volume_errors[0].severity == "error"

    def test_oversized_single_axis(self):
        """Only the oversized axis triggers a warning."""
        box = _generate_box({"width": 100, "height": 100, "depth": 300})
        warnings = validate(box, PROFILES["fdm_generic"])
        volume_errors = [w for w in warnings if w.category == "build_volume"]
        # Only Z exceeds 250mm limit
        assert len(volume_errors) == 1
        assert "Z" in volume_errors[0].message

    def test_fits_large_fdm(self):
        """Same 300mm-deep box fits in large FDM."""
        box = _generate_box({"width": 100, "height": 100, "depth": 300})
        warnings = validate(box, PROFILES["large_fdm"])
        volume_errors = [w for w in warnings if w.category == "build_volume"]
        assert len(volume_errors) == 0

    def test_non_manifold_warning(self):
        """Non-manifold mesh triggers a warning."""
        box = _generate_box({"width": 50, "height": 50, "depth": 50})
        box["manifold"] = False
        warnings = validate(box, PROFILES["fdm_generic"])
        manifold_warns = [w for w in warnings if w.category == "mesh_validity"]
        assert len(manifold_warns) == 1
        assert manifold_warns[0].severity == "warning"

    def test_empty_mesh_error(self):
        """Empty mesh is an error, not a silent pass."""
        mesh = {
            "vertices": np.empty((0, 3), dtype=np.float64),
            "faces": np.empty((0, 3), dtype=np.int64),
            "manifold": False,
        }
        warnings = validate(mesh, PROFILES["fdm_generic"])
        assert any(w.severity == "error" for w in warnings)

    def test_validation_does_not_modify_geometry(self):
        """Critical rule: validate() never changes the mesh."""
        box = _generate_box({"width": 500, "height": 500, "depth": 500})
        verts_before = box["vertices"].copy()
        faces_before = box["faces"].copy()

        validate(box, PROFILES["fdm_generic"])

        assert (box["vertices"] == verts_before).all()
        assert (box["faces"] == faces_before).all()

    def test_warning_has_details(self):
        """Warnings include machine-readable details."""
        box = _generate_box({"width": 500, "height": 100, "depth": 100})
        warnings = validate(box, PROFILES["fdm_generic"])
        volume_errors = [w for w in warnings if w.category == "build_volume"]
        assert len(volume_errors) == 1
        assert "part_size" in volume_errors[0].details
        assert "limit" in volume_errors[0].details


class TestBackwardPropagation:
    """Printer constraints propagate backward into the field."""

    def test_propagate_fdm(self):
        params = propagate_constraints(PROFILES["fdm_generic"])
        assert params["min_wall_thickness"] == 0.8
        assert params["min_feature_size"] == 0.4
        assert params["max_x"] == 220.0
        assert params["nozzle_diameter"] == 0.4

    def test_propagate_sla(self):
        params = propagate_constraints(PROFILES["sla_generic"])
        assert params["min_feature_size"] == 0.05
        assert params["min_wall_thickness"] == 0.3
