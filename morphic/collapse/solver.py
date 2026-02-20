"""Constraint solver — orchestrates the full collapse pipeline.

Resolves constraints in dependency order:
    CLASS → DIMENSION → FEATURE (booleans) → MODIFIER → OPTIMIZATION

This is where the constraint graph becomes geometry. The solver reads
the active constraints, generates primitive shapes, applies boolean
operations for features, handles modifiers, and applies generative
optimizations (topology, lattice, voronoi).

The solver replaces direct calls to primitives.collapse_to_mesh(),
adding support for features (hole, boss, slot) and modifiers (extrude).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from morphic.constraints import Constraint, ConstraintKind
from morphic.collapse.boolean import mesh_subtract, mesh_union
from morphic.collapse.extrude import extrude_profile
from morphic.collapse.primitives import (
    _extract_dimensions,
    _generate_box,
    _generate_cylinder,
    _generate_sphere,
)


def solve(constraints: list[Constraint]) -> dict[str, Any]:
    """Resolve a list of active constraints into a triangle mesh.

    Processes constraints in kind-priority order:
    1. CLASS — determine base shape type
    2. DIMENSION — extract dimensional parameters
    3. FEATURE — apply boolean operations (hole, boss, slot)
    4. MODIFIER — apply transformations (extrude)
    5. OPTIMIZATION — apply generative collapse (topology, lattice, voronoi)

    Args:
        constraints: Active (non-retracted) constraints from a field.

    Returns:
        Mesh dict: {"vertices": ndarray, "faces": ndarray, "manifold": bool}

    Raises:
        ValueError: If no CLASS constraint is found.
        ValueError: If the shape class is unknown.
    """
    class_constraints = [c for c in constraints if c.kind == ConstraintKind.CLASS]
    if not class_constraints:
        raise ValueError("No CLASS constraint — cannot determine shape type")

    shape_class = class_constraints[0].params_dict.get("value", "")
    dims = _extract_dimensions(constraints)
    features = [c for c in constraints if c.kind == ConstraintKind.FEATURE]
    modifiers = [c for c in constraints if c.kind == ConstraintKind.MODIFIER]

    # Step 1: Generate base shape from CLASS + DIMENSION
    mesh = _resolve_base_shape(shape_class, dims, constraints)

    # Step 2: Apply FEATURE constraints (booleans)
    for feature in features:
        mesh = _apply_feature(mesh, feature, dims)

    # Step 3: Apply MODIFIER constraints
    for modifier in modifiers:
        mesh = _apply_modifier(mesh, modifier, dims)

    # Step 4: Apply OPTIMIZATION constraints (generative collapse)
    optimizations = [c for c in constraints if c.kind == ConstraintKind.OPTIMIZATION]
    for opt in optimizations:
        mesh = _apply_optimization(mesh, opt)

    return mesh


def _resolve_base_shape(
    shape_class: str,
    dims: dict[str, float],
    constraints: list[Constraint],
) -> dict[str, Any]:
    """Generate the base primitive mesh from CLASS and DIMENSION constraints."""
    if shape_class == "box":
        return _generate_box(dims)
    elif shape_class == "cylinder":
        return _generate_cylinder(dims)
    elif shape_class == "sphere":
        return _generate_sphere(dims)
    elif shape_class == "extrude":
        return _resolve_extrude(dims, constraints)
    else:
        raise ValueError(f"Unknown shape class: {shape_class!r}")


def _resolve_extrude(
    dims: dict[str, Any],
    constraints: list[Constraint],
) -> dict[str, Any]:
    """Resolve an extrude CLASS by finding profile, direction, and distance in DIMENSION params."""
    # Look through all DIMENSION constraints for profile data
    all_dims: dict[str, Any] = {}
    for c in constraints:
        if c.kind == ConstraintKind.DIMENSION:
            all_dims.update(c.params_dict)

    profile = all_dims.get("profile")
    direction = all_dims.get("direction", [0, 0, 1])
    distance = all_dims.get("distance", 1.0)

    if profile is None:
        raise ValueError("Extrude shape requires 'profile' in DIMENSION constraints")

    profile_2d = np.asarray(profile, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)

    return extrude_profile(profile_2d, direction, float(distance))


def _apply_feature(
    mesh: dict[str, Any],
    feature: Constraint,
    dims: dict[str, float],
) -> dict[str, Any]:
    """Apply a single FEATURE constraint to the current mesh via boolean operations.

    Supported features:
    - hole: subtract a cylinder (axis, radius, depth)
    - slot: subtract a box (width, height, depth)
    - boss: union a cylinder on a face (face, radius, height)
    - fillet: stub for Phase 3 (pass through)
    """
    params = feature.params_dict
    kind = params.get("kind", "")

    if kind == "hole":
        return _apply_hole(mesh, params, dims)
    elif kind == "slot":
        return _apply_slot(mesh, params, dims)
    elif kind == "boss":
        return _apply_boss(mesh, params, dims)
    elif kind == "fillet":
        # Phase 3 stub — pass through unchanged
        return mesh
    else:
        # Unknown features pass through silently
        return mesh


def _apply_hole(
    mesh: dict[str, Any],
    params: dict[str, Any],
    parent_dims: dict[str, float],
) -> dict[str, Any]:
    """Subtract a cylinder from the mesh to create a hole.

    The hole is centered at origin and aligned to the specified axis.
    """
    radius = params.get("radius", 1.0)
    axis = params.get("axis", "z")
    depth = params.get("depth", parent_dims.get("depth", parent_dims.get("height", 10.0)))

    # Generate a cylinder for the hole
    hole_dims = {"radius": float(radius), "height": float(depth)}
    hole_mesh = _generate_cylinder(hole_dims)

    # Rotate cylinder to align with the specified axis
    # Default cylinder is along Y axis, so we need to rotate
    hole_mesh = _orient_cylinder(hole_mesh, axis)

    return mesh_subtract(mesh, hole_mesh)


def _apply_slot(
    mesh: dict[str, Any],
    params: dict[str, Any],
    parent_dims: dict[str, float],
) -> dict[str, Any]:
    """Subtract a box from the mesh to create a slot."""
    width = params.get("width", 5.0)
    height = params.get("height", 5.0)
    depth = params.get("depth", parent_dims.get("depth", 10.0))

    slot_dims = {"width": float(width), "height": float(height), "depth": float(depth)}
    slot_mesh = _generate_box(slot_dims)

    return mesh_subtract(mesh, slot_mesh)


def _apply_boss(
    mesh: dict[str, Any],
    params: dict[str, Any],
    parent_dims: dict[str, float],
) -> dict[str, Any]:
    """Union a cylinder onto a face of the mesh to create a boss.

    The boss is positioned on the specified face of the parent body.
    """
    radius = params.get("radius", 5.0)
    height = params.get("height", 10.0)
    face = params.get("face", "top")

    boss_dims = {"radius": float(radius), "height": float(height)}
    boss_mesh = _generate_cylinder(boss_dims)

    # Position the boss on the specified face
    boss_mesh = _position_on_face(boss_mesh, face, parent_dims, float(height))

    return mesh_union(mesh, boss_mesh)


def _orient_cylinder(
    mesh: dict[str, Any],
    axis: str,
) -> dict[str, Any]:
    """Rotate a Y-axis cylinder mesh to align with the specified axis."""
    verts = mesh["vertices"].copy()

    if axis == "y":
        pass  # already aligned
    elif axis == "x":
        # Rotate 90° around Z: (x,y,z) → (y,-x,z) → actually swap Y→X
        # Y-axis cylinder → X-axis cylinder: swap x and y
        verts_new = np.column_stack([verts[:, 1], verts[:, 0], verts[:, 2]])
        verts = verts_new
    elif axis == "z":
        # Y-axis cylinder → Z-axis cylinder: swap y and z
        verts_new = np.column_stack([verts[:, 0], verts[:, 2], verts[:, 1]])
        verts = verts_new

    return {"vertices": verts, "faces": mesh["faces"].copy(), "manifold": mesh["manifold"]}


def _position_on_face(
    mesh: dict[str, Any],
    face: str,
    parent_dims: dict[str, float],
    boss_height: float,
) -> dict[str, Any]:
    """Translate a mesh to sit on a face of the parent body."""
    verts = mesh["vertices"].copy()
    parent_h = parent_dims.get("height", 1.0) / 2

    if face == "top":
        # Move boss up so its bottom touches the parent's top face
        # Boss cylinder is centered at origin along Y, so shift up by parent_h + boss_h/2
        verts[:, 1] += parent_h + boss_height / 2
    elif face == "bottom":
        verts[:, 1] -= parent_h + boss_height / 2
    elif face == "front":
        parent_d = parent_dims.get("depth", 1.0) / 2
        verts[:, 2] += parent_d + boss_height / 2
    elif face == "back":
        parent_d = parent_dims.get("depth", 1.0) / 2
        verts[:, 2] -= parent_d + boss_height / 2

    return {"vertices": verts, "faces": mesh["faces"].copy(), "manifold": mesh["manifold"]}


def _apply_modifier(
    mesh: dict[str, Any],
    modifier: Constraint,
    dims: dict[str, float],
) -> dict[str, Any]:
    """Apply a MODIFIER constraint to the mesh.

    Supported modifiers:
    - shell: stub for Phase 3
    - extrude: use extrude_profile
    """
    params = modifier.params_dict
    kind = params.get("kind", "")

    if kind == "shell":
        # Phase 3 stub
        return mesh
    elif kind == "extrude":
        profile = params.get("profile")
        direction = params.get("direction", [0, 0, 1])
        distance = params.get("distance", 1.0)
        if profile is not None:
            profile_2d = np.asarray(profile, dtype=np.float64)
            direction_vec = np.asarray(direction, dtype=np.float64)
            return extrude_profile(profile_2d, direction_vec, float(distance))
        return mesh
    else:
        return mesh


def _apply_optimization(
    mesh: dict[str, Any],
    opt: Constraint,
) -> dict[str, Any]:
    """Apply an OPTIMIZATION constraint to the mesh via generative collapse.

    Dispatches to topology_optimize, lattice_infill, or voronoi_structure
    based on the 'kind' parameter. Unknown kinds pass through unchanged.

    Uses lazy import to avoid circular dependencies (matches field.py pattern).
    """
    params = opt.params_dict
    kind = params.get("kind", "")

    # Lazy import to avoid circular deps
    from morphic.collapse.generative import (
        lattice_infill,
        topology_optimize,
        voronoi_structure,
    )

    if kind == "topology":
        return topology_optimize(
            mesh,
            density=params.get("density", 0.5),
            resolution=params.get("resolution", 8),
            load_direction=params.get("load_direction"),
        )
    elif kind == "lattice":
        return lattice_infill(
            mesh,
            cell_size=params.get("cell_size", 10.0),
            pattern=params.get("pattern", "grid"),
            resolution=params.get("resolution", 8),
        )
    elif kind == "voronoi":
        return voronoi_structure(
            mesh,
            num_cells=params.get("num_cells", 8),
            seed=params.get("seed"),
            resolution=params.get("resolution", 8),
        )
    else:
        return mesh
