"""Collapse functions — force constrained fields into concrete geometry."""

from morphic.collapse.boolean import (
    mesh_intersect,
    mesh_subtract,
    mesh_union,
    point_in_mesh,
    ray_triangle_intersect,
)
from morphic.collapse.extrude import extrude_profile, revolve_profile, triangulate_polygon
from morphic.collapse.mesh import (
    compute_bounding_box,
    compute_face_normal,
    mesh_stats,
    optimize_vertices,
    remove_degenerate_faces,
)
from morphic.collapse.primitives import collapse_to_mesh
from morphic.collapse.solver import solve
from morphic.collapse.slicer import Layer, LayerContour, slice_mesh
from morphic.collapse.stl import export_stl, read_stl_header
from morphic.collapse.toolpath import (
    MoveType,
    Toolpath,
    ToolpathMove,
    collapse_to_gcode,
    emit_gcode,
    generate_toolpath,
)
from morphic.collapse.generative import lattice_infill, topology_optimize, voronoi_structure
from morphic.collapse.transform import mirror, rotate, scale, translate

__all__ = [
    "Layer",
    "LayerContour",
    "MoveType",
    "Toolpath",
    "ToolpathMove",
    "collapse_to_gcode",
    "collapse_to_mesh",
    "compute_bounding_box",
    "compute_face_normal",
    "emit_gcode",
    "export_stl",
    "extrude_profile",
    "generate_toolpath",
    "lattice_infill",
    "mesh_intersect",
    "mesh_stats",
    "mesh_subtract",
    "mesh_union",
    "mirror",
    "optimize_vertices",
    "point_in_mesh",
    "ray_triangle_intersect",
    "read_stl_header",
    "remove_degenerate_faces",
    "revolve_profile",
    "rotate",
    "scale",
    "slice_mesh",
    "solve",
    "topology_optimize",
    "translate",
    "triangulate_polygon",
    "voronoi_structure",
]
