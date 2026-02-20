"""Collapse functions — force constrained fields into concrete geometry."""

from morphic.collapse.boolean import (
    mesh_intersect,
    mesh_subtract,
    mesh_union,
    point_in_mesh,
    ray_triangle_intersect,
)
from morphic.collapse.extrude import extrude_profile, revolve_profile, triangulate_polygon
from morphic.collapse.primitives import collapse_to_mesh
from morphic.collapse.solver import solve

__all__ = [
    "collapse_to_mesh",
    "extrude_profile",
    "mesh_intersect",
    "mesh_subtract",
    "mesh_union",
    "point_in_mesh",
    "ray_triangle_intersect",
    "revolve_profile",
    "solve",
    "triangulate_polygon",
]
