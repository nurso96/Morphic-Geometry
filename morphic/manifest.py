"""Manufacturing manifest — printer profiles and geometry validation.

Connects the morphic field to the physical world by defining manufacturing
constraints. Printer profiles describe machine capabilities, and validation
checks geometry against those limits.

Key rule: validation returns warnings, NEVER silently modifies geometry.
The morphic field is truth — manufacturing constraints inform, not override.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from morphic.collapse.mesh import compute_bounding_box


@dataclass(frozen=True)
class PrinterProfile:
    """A manufacturing target's physical capabilities.

    Describes what a specific 3D printer (or CNC, laser cutter, etc.)
    can produce. Used by validate() to check geometry feasibility.

    Attributes:
        name: Human-readable profile name.
        build_volume: Maximum printable size (x, y, z) in mm.
        min_feature_size: Smallest producible detail in mm.
        min_wall_thickness: Thinnest printable wall in mm.
        layer_height_range: (min, max) layer height in mm.
        nozzle_diameter: Nozzle opening in mm (FDM-specific).
    """

    name: str
    build_volume: tuple[float, float, float]
    min_feature_size: float
    min_wall_thickness: float
    layer_height_range: tuple[float, float] = (0.1, 0.3)
    nozzle_diameter: float = 0.4


# Built-in printer profiles
PROFILES: dict[str, PrinterProfile] = {
    "fdm_generic": PrinterProfile(
        name="Generic FDM",
        build_volume=(220.0, 220.0, 250.0),
        min_feature_size=0.4,
        min_wall_thickness=0.8,
        layer_height_range=(0.1, 0.3),
        nozzle_diameter=0.4,
    ),
    "sla_generic": PrinterProfile(
        name="Generic SLA",
        build_volume=(128.0, 80.0, 150.0),
        min_feature_size=0.05,
        min_wall_thickness=0.3,
        layer_height_range=(0.025, 0.1),
        nozzle_diameter=0.0,
    ),
    "large_fdm": PrinterProfile(
        name="Large Format FDM",
        build_volume=(400.0, 400.0, 500.0),
        min_feature_size=0.6,
        min_wall_thickness=1.2,
        layer_height_range=(0.15, 0.5),
        nozzle_diameter=0.6,
    ),
}


@dataclass
class ManufacturingWarning:
    """A single validation warning.

    Warnings inform but never modify. The geometry is preserved exactly
    as the constraints define it.

    Attributes:
        severity: 'info', 'warning', or 'error'.
        category: What was checked (e.g. 'build_volume', 'wall_thickness').
        message: Human-readable description of the issue.
        details: Optional machine-readable context.
    """

    severity: str
    category: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


def validate(
    mesh: dict[str, Any],
    profile: PrinterProfile,
) -> list[ManufacturingWarning]:
    """Validate a collapsed mesh against a printer profile.

    Checks geometry feasibility WITHOUT modifying the mesh. Returns
    a list of warnings — empty list means geometry is producible.

    Checks performed:
    1. Build volume: does the part fit?
    2. Minimum feature size: are all dimensions above the threshold?
    3. Mesh validity: are there faces to print?

    Args:
        mesh: Standard mesh dict with 'vertices' and 'faces'.
        profile: Printer profile to validate against.

    Returns:
        List of ManufacturingWarning objects (empty = all clear).
    """
    warnings: list[ManufacturingWarning] = []
    vertices = mesh["vertices"]
    faces = mesh["faces"]

    # Check: any geometry at all?
    if len(faces) == 0:
        warnings.append(ManufacturingWarning(
            severity="error",
            category="mesh_validity",
            message="Mesh has no faces — nothing to manufacture.",
        ))
        return warnings

    if len(vertices) == 0:
        warnings.append(ManufacturingWarning(
            severity="error",
            category="mesh_validity",
            message="Mesh has no vertices — nothing to manufacture.",
        ))
        return warnings

    # Check: build volume
    bbox = compute_bounding_box(vertices)
    part_size = bbox["size"]
    bv = profile.build_volume

    for axis_idx, axis_name in enumerate(("X", "Y", "Z")):
        if part_size[axis_idx] > bv[axis_idx]:
            warnings.append(ManufacturingWarning(
                severity="error",
                category="build_volume",
                message=(
                    f"Part {axis_name} dimension ({part_size[axis_idx]:.1f}mm) "
                    f"exceeds {profile.name} build volume ({bv[axis_idx]:.1f}mm)."
                ),
                details={
                    "axis": axis_name,
                    "part_size": float(part_size[axis_idx]),
                    "limit": bv[axis_idx],
                },
            ))

    # Check: minimum feature size
    for axis_idx, axis_name in enumerate(("X", "Y", "Z")):
        if 0 < part_size[axis_idx] < profile.min_feature_size:
            warnings.append(ManufacturingWarning(
                severity="warning",
                category="feature_size",
                message=(
                    f"Part {axis_name} dimension ({part_size[axis_idx]:.2f}mm) "
                    f"is below minimum feature size ({profile.min_feature_size}mm) "
                    f"for {profile.name}."
                ),
                details={
                    "axis": axis_name,
                    "part_size": float(part_size[axis_idx]),
                    "limit": profile.min_feature_size,
                },
            ))

    # Check: manifold status
    if not mesh.get("manifold", True):
        warnings.append(ManufacturingWarning(
            severity="warning",
            category="mesh_validity",
            message=(
                "Mesh is non-manifold. Some slicers may produce artifacts. "
                "Consider mesh repair before printing."
            ),
        ))

    return warnings


def propagate_constraints(
    profile: PrinterProfile,
) -> dict[str, Any]:
    """Generate backward constraints from a printer profile.

    Returns constraint parameters that should be added to the field
    as MANUFACTURING constraints, informing the solver of physical limits.

    This is backward propagation: the manufacturing target influences
    the constraint graph, not the geometry directly.

    Args:
        profile: Printer profile to extract constraints from.

    Returns:
        Dict of manufacturing constraint parameters.
    """
    return {
        "min_feature_size": profile.min_feature_size,
        "min_wall_thickness": profile.min_wall_thickness,
        "max_x": profile.build_volume[0],
        "max_y": profile.build_volume[1],
        "max_z": profile.build_volume[2],
        "layer_height_min": profile.layer_height_range[0],
        "layer_height_max": profile.layer_height_range[1],
        "nozzle_diameter": profile.nozzle_diameter,
    }
