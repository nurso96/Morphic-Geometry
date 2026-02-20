"""Toolpath generation — contours to G-code motion commands.

The slicer IS the collapse function. This module takes sliced layer
contours and generates FDM toolpaths with G-code output. For shapes
recognized as geometric primitives (circles, arcs), it emits G2/G3
arc commands instead of linearized line segments.

Traditional:  NL → Geometry → STL → Slicer → G-code → Firmware
Morphic:      NL → Constraints → Collapse(target=gcode) → G-code

The STL never exists. Mathematical exact geometry goes straight
to motion commands.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any

import numpy as np

from morphic.collapse.slicer import Layer, LayerContour, slice_mesh
from morphic.manifest import PrinterProfile, PROFILES


class MoveType(Enum):
    """Type of toolpath move."""

    TRAVEL = auto()    # non-printing rapid move
    PRINT = auto()     # linear extrusion move (G1)
    ARC_CW = auto()    # clockwise arc (G2)
    ARC_CCW = auto()   # counter-clockwise arc (G3)


@dataclass
class ToolpathMove:
    """A single toolpath segment.

    Attributes:
        move_type: TRAVEL, PRINT, ARC_CW, or ARC_CCW.
        x, y, z: Target position in mm.
        e: Extrusion amount (mm of filament).
        f: Feed rate (mm/min).
        i, j: Arc center offset (relative to start, for G2/G3).
    """

    move_type: MoveType
    x: float
    y: float
    z: float
    e: float = 0.0
    f: float = 0.0
    i: float | None = None
    j: float | None = None


@dataclass
class Toolpath:
    """Complete toolpath for a print job.

    Attributes:
        moves: Ordered list of toolpath moves.
        layer_count: Number of layers.
        total_extrusion: Total filament used in mm.
        total_travel: Total non-print travel distance in mm.
        has_arcs: Whether any arc moves (G2/G3) were generated.
    """

    moves: list[ToolpathMove] = field(default_factory=list)
    layer_count: int = 0
    total_extrusion: float = 0.0
    total_travel: float = 0.0
    has_arcs: bool = False


def _detect_circle(
    points: np.ndarray,
    tolerance: float = 0.5,
) -> tuple[np.ndarray, float] | None:
    """Detect if a contour is a circle.

    Fits a circle to the points and checks if all points lie
    within tolerance of the fitted radius AND that points are
    distributed around the full circumference (no large angular gaps).

    Args:
        points: Contour points (N, 2).
        tolerance: Max deviation from circle in mm.

    Returns:
        (center, radius) if circular, None otherwise.
    """
    if len(points) < 8:
        return None

    # Centroid as initial center estimate
    center = points.mean(axis=0)
    radii = np.linalg.norm(points - center, axis=1)
    mean_radius = radii.mean()

    if mean_radius < 0.1:
        return None

    # Check if all points are within tolerance of mean radius
    max_deviation = np.abs(radii - mean_radius).max()
    if max_deviation >= tolerance:
        return None

    # Check angular coverage — reject contours where points cluster
    # (e.g. rectangle corners that accidentally lie near a circle)
    offsets = points - center
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    angles_sorted = np.sort(angles)
    # Compute gaps between consecutive angles (wrapping around)
    gaps = np.diff(angles_sorted)
    wrap_gap = (2 * np.pi) - (angles_sorted[-1] - angles_sorted[0])
    max_gap = max(gaps.max(), wrap_gap)

    # A real circle should have points distributed around the full 360°.
    # Max gap must be less than 90° (π/2) — generous for 8+ points.
    if max_gap >= np.pi / 2:
        return None

    return (center, float(mean_radius))


def _extrusion_length(
    distance: float,
    layer_height: float,
    nozzle_diameter: float,
    filament_diameter: float = 1.75,
) -> float:
    """Calculate filament extrusion for a given print distance.

    Uses volumetric calculation: extruded volume = cross-section * distance.
    Cross-section approximated as rectangle: layer_height * nozzle_diameter.

    Args:
        distance: Travel distance in mm.
        layer_height: Layer height in mm.
        nozzle_diameter: Nozzle diameter in mm.
        filament_diameter: Input filament diameter in mm.

    Returns:
        Filament length to extrude in mm.
    """
    extrusion_area = layer_height * nozzle_diameter
    filament_area = np.pi * (filament_diameter / 2) ** 2
    return distance * extrusion_area / filament_area


def generate_toolpath(
    mesh: dict[str, Any],
    profile: PrinterProfile | None = None,
    layer_height: float | None = None,
    print_speed: float = 1800.0,
    travel_speed: float = 3000.0,
) -> Toolpath:
    """Generate a complete FDM toolpath from a collapsed mesh.

    This is the collapse-to-motion path: mesh geometry becomes
    printer motion commands directly.

    For circular contours, emits G2/G3 arc commands instead of
    linearized G1 segments — mathematically exact curves.

    Args:
        mesh: Standard mesh dict.
        profile: Printer profile. Defaults to fdm_generic.
        layer_height: Override layer height. Defaults to profile midpoint.
        print_speed: Print feed rate in mm/min.
        travel_speed: Travel feed rate in mm/min.

    Returns:
        Toolpath with all moves, statistics, and arc detection flag.
    """
    if profile is None:
        profile = PROFILES["fdm_generic"]

    if layer_height is None:
        lh_range = profile.layer_height_range
        layer_height = (lh_range[0] + lh_range[1]) / 2

    nozzle = profile.nozzle_diameter
    toolpath = Toolpath()
    total_e = 0.0

    # Slice the mesh
    layers = slice_mesh(mesh, layer_height)
    toolpath.layer_count = len(layers)

    for layer in layers:
        z = layer.z

        for contour in layer.contours:
            if contour.is_hole:
                continue  # skip holes for now (Phase 5 limitation)

            points = contour.points
            if len(points) < 3:
                continue

            # Check if contour is circular → emit arc
            circle = _detect_circle(points)

            if circle is not None:
                center, radius = circle
                toolpath.has_arcs = True

                # Travel to start of arc
                start_x = center[0] + radius
                start_y = center[1]
                toolpath.moves.append(ToolpathMove(
                    move_type=MoveType.TRAVEL,
                    x=start_x, y=start_y, z=z,
                    f=travel_speed,
                ))
                toolpath.total_travel += np.sqrt(
                    (start_x) ** 2 + (start_y) ** 2
                )

                # Full circle as G2 (CW arc)
                circumference = 2 * np.pi * radius
                e = _extrusion_length(circumference, layer_height, nozzle)
                total_e += e
                toolpath.moves.append(ToolpathMove(
                    move_type=MoveType.ARC_CW,
                    x=start_x, y=start_y, z=z,
                    e=e, f=print_speed,
                    i=-(radius), j=0.0,
                ))
            else:
                # Linear contour: emit G1 moves
                # Travel to first point
                toolpath.moves.append(ToolpathMove(
                    move_type=MoveType.TRAVEL,
                    x=float(points[0][0]), y=float(points[0][1]), z=z,
                    f=travel_speed,
                ))

                # Print along contour
                for k in range(1, len(points)):
                    dx = points[k][0] - points[k - 1][0]
                    dy = points[k][1] - points[k - 1][1]
                    dist = np.sqrt(dx ** 2 + dy ** 2)
                    e = _extrusion_length(dist, layer_height, nozzle)
                    total_e += e
                    toolpath.moves.append(ToolpathMove(
                        move_type=MoveType.PRINT,
                        x=float(points[k][0]), y=float(points[k][1]), z=z,
                        e=e, f=print_speed,
                    ))

                # Close the contour
                dx = points[0][0] - points[-1][0]
                dy = points[0][1] - points[-1][1]
                dist = np.sqrt(dx ** 2 + dy ** 2)
                if dist > 1e-6:
                    e = _extrusion_length(dist, layer_height, nozzle)
                    total_e += e
                    toolpath.moves.append(ToolpathMove(
                        move_type=MoveType.PRINT,
                        x=float(points[0][0]), y=float(points[0][1]), z=z,
                        e=e, f=print_speed,
                    ))

    toolpath.total_extrusion = total_e
    return toolpath


def emit_gcode(
    toolpath: Toolpath,
    header: bool = True,
) -> str:
    """Convert a toolpath to G-code text.

    Emits standard Marlin-compatible G-code with:
    - G0/G1 for linear moves
    - G2/G3 for arc moves (mathematically exact curves)
    - Proper extrusion tracking (E values)

    Args:
        toolpath: The toolpath to convert.
        header: Whether to include start/end G-code.

    Returns:
        Complete G-code as a string.
    """
    lines: list[str] = []

    if header:
        lines.append("; Generated by Morphic Geometry")
        lines.append("; Direct constraint-to-motion collapse")
        lines.append(f"; Layers: {toolpath.layer_count}")
        lines.append(f"; Total extrusion: {toolpath.total_extrusion:.2f}mm")
        if toolpath.has_arcs:
            lines.append("; Arc commands enabled (G2/G3)")
        lines.append("")
        lines.append("G90 ; absolute positioning")
        lines.append("M82 ; absolute extrusion")
        lines.append("G28 ; home all axes")
        lines.append("G92 E0 ; reset extruder")
        lines.append("")

    cumulative_e = 0.0
    current_z = -1.0
    layer_num = 0

    for move in toolpath.moves:
        # Layer change comment
        if move.z != current_z:
            current_z = move.z
            lines.append(f"; Layer {layer_num}, Z={current_z:.3f}")
            layer_num += 1

        if move.move_type == MoveType.TRAVEL:
            lines.append(
                f"G0 X{move.x:.3f} Y{move.y:.3f} Z{move.z:.3f} F{move.f:.0f}"
            )
        elif move.move_type == MoveType.PRINT:
            cumulative_e += move.e
            lines.append(
                f"G1 X{move.x:.3f} Y{move.y:.3f} "
                f"E{cumulative_e:.4f} F{move.f:.0f}"
            )
        elif move.move_type == MoveType.ARC_CW:
            cumulative_e += move.e
            lines.append(
                f"G2 X{move.x:.3f} Y{move.y:.3f} "
                f"I{move.i:.3f} J{move.j:.3f} "
                f"E{cumulative_e:.4f} F{move.f:.0f}"
            )
        elif move.move_type == MoveType.ARC_CCW:
            cumulative_e += move.e
            lines.append(
                f"G3 X{move.x:.3f} Y{move.y:.3f} "
                f"I{move.i:.3f} J{move.j:.3f} "
                f"E{cumulative_e:.4f} F{move.f:.0f}"
            )

    if header:
        lines.append("")
        lines.append("G0 Z10 ; lift nozzle")
        lines.append("M84 ; disable motors")
        lines.append(f"; Total filament: {cumulative_e:.2f}mm")

    return "\n".join(lines) + "\n"


def _orient_for_printing(mesh: dict[str, Any]) -> dict[str, Any]:
    """Orient a mesh for Z-axis FDM printing.

    The solver produces shapes with height along Y (math convention).
    FDM slicing cuts along Z (build direction). Swap Y and Z axes
    so that the shape's height becomes the build direction.

    """
    verts = mesh["vertices"].copy()
    # Swap Y and Z: (x, y, z) → (x, z, y)
    verts_reoriented = np.column_stack([verts[:, 0], verts[:, 2], verts[:, 1]])
    return {
        "vertices": verts_reoriented,
        "faces": mesh["faces"].copy(),
        "manifold": mesh.get("manifold", True),
    }


def collapse_to_gcode(
    constraints: list,
    profile: PrinterProfile | None = None,
    layer_height: float | None = None,
) -> dict[str, Any]:
    """Collapse constraints directly to G-code — the STL never exists.

    This is the morphic manufacturing collapse: constraints in,
    motion commands out. The mesh is an intermediate step that
    never needs to be saved.

    Args:
        constraints: Active constraints from a field.
        profile: Printer profile.
        layer_height: Override layer height.

    Returns:
        Dict with 'gcode' (str), 'toolpath' (Toolpath), 'stats' (dict).
    """
    from morphic.collapse.solver import solve

    # Collapse to mesh (internal, never exported)
    mesh = solve(constraints)

    # Orient for FDM: solver uses Y-up, slicer uses Z-up
    mesh = _orient_for_printing(mesh)

    # Generate toolpath
    tp = generate_toolpath(mesh, profile, layer_height)

    # Emit G-code
    gcode = emit_gcode(tp)

    return {
        "gcode": gcode,
        "toolpath": tp,
        "stats": {
            "layer_count": tp.layer_count,
            "total_extrusion_mm": tp.total_extrusion,
            "has_arcs": tp.has_arcs,
            "move_count": len(tp.moves),
        },
    }
