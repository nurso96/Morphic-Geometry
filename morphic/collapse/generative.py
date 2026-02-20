"""Generative collapse — topology optimization, lattice infill, Voronoi structure.

Transforms collapsed meshes into optimized geometry via voxel-based algorithms.
All three algorithms share a common foundation: voxelize the mesh interior,
apply an algorithm to the voxel grid, extract a surface mesh from the result.

Voxelization uses point_in_mesh ray-casting for interior classification.
Surface extraction emits quad faces (2 tris) at solid/empty boundaries only.

All functions are pure — same inputs produce identical outputs every time.
Determinism is enforced: no unseeded RNG, tie-breaking by grid index.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from morphic.collapse.boolean import point_in_mesh
from morphic.collapse.mesh import compute_bounding_box


def _voxelize_mesh(
    mesh: dict[str, Any],
    resolution: int = 8,
) -> dict[str, Any]:
    """Convert a triangle mesh interior into a 3D boolean voxel grid.

    Classifies grid points as inside/outside using ray-casting. The grid
    is uniform with voxel size determined by the longest bbox axis divided
    by resolution.

    Args:
        mesh: Standard mesh dict with vertices, faces.
        resolution: Grid divisions along the longest axis. Higher = finer
            but O(n^3) classification cost. Default 8 (~512 voxels).

    Returns:
        Dict with:
            grid: 3D bool ndarray (ni, nj, nk) — True = solid
            origin: (3,) ndarray — world position of grid corner (0,0,0)
            voxel_size: float — edge length of each cubic voxel
    """
    bbox = compute_bounding_box(mesh["vertices"])
    size = bbox["size"]
    voxel_size = float(np.max(size)) / resolution

    # Guard against degenerate meshes
    if voxel_size < 1e-12:
        voxel_size = 1.0

    ni = max(1, math.ceil(size[0] / voxel_size))
    nj = max(1, math.ceil(size[1] / voxel_size))
    nk = max(1, math.ceil(size[2] / voxel_size))

    origin = bbox["min"].copy()
    grid = np.zeros((ni, nj, nk), dtype=bool)

    vertices = mesh["vertices"]
    faces = mesh["faces"]

    for i in range(ni):
        for j in range(nj):
            for k in range(nk):
                # Sample at voxel center
                point = origin + np.array([
                    (i + 0.5) * voxel_size,
                    (j + 0.5) * voxel_size,
                    (k + 0.5) * voxel_size,
                ])
                grid[i, j, k] = point_in_mesh(point, vertices, faces)

    return {
        "grid": grid,
        "origin": origin,
        "voxel_size": voxel_size,
    }


def _voxels_to_mesh(
    grid: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
) -> dict[str, Any]:
    """Extract a triangle mesh from a boolean voxel grid.

    Emits quad faces (split into 2 triangles) only at solid/empty
    boundaries. Adjacent solid voxels share no internal faces.
    Vertices are deduplicated via position rounding.

    Args:
        grid: 3D bool array (ni, nj, nk).
        origin: World position of grid corner (0,0,0).
        voxel_size: Edge length of each voxel.

    Returns:
        Mesh dict. manifold=False (voxel meshes have T-junctions).
    """
    ni, nj, nk = grid.shape
    vs = voxel_size

    # Vertex deduplication
    vert_map: dict[tuple, int] = {}
    verts_list: list[np.ndarray] = []
    faces_list: list[list[int]] = []

    def _get_vert(pos: np.ndarray) -> int:
        key = tuple(np.round(pos, 8))
        if key not in vert_map:
            vert_map[key] = len(verts_list)
            verts_list.append(pos.copy())
        return vert_map[key]

    def _emit_quad(v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, v3: np.ndarray) -> None:
        """Emit two CCW triangles for a quad (v0,v1,v2,v3)."""
        i0 = _get_vert(v0)
        i1 = _get_vert(v1)
        i2 = _get_vert(v2)
        i3 = _get_vert(v3)
        faces_list.append([i0, i1, i2])
        faces_list.append([i0, i2, i3])

    # 6 face directions: (axis, sign, quad vertices relative to voxel corner)
    # Each voxel corner is at origin + (i, j, k) * vs
    for i in range(ni):
        for j in range(nj):
            for k in range(nk):
                if not grid[i, j, k]:
                    continue

                corner = origin + np.array([i, j, k], dtype=np.float64) * vs

                # -X face (i-1 is empty or boundary)
                if i == 0 or not grid[i - 1, j, k]:
                    _emit_quad(
                        corner + np.array([0, 0, 0]) * vs,
                        corner + np.array([0, 0, 1]) * vs,
                        corner + np.array([0, 1, 1]) * vs,
                        corner + np.array([0, 1, 0]) * vs,
                    )

                # +X face
                if i == ni - 1 or not grid[i + 1, j, k]:
                    _emit_quad(
                        corner + np.array([1, 0, 0]) * vs,
                        corner + np.array([1, 1, 0]) * vs,
                        corner + np.array([1, 1, 1]) * vs,
                        corner + np.array([1, 0, 1]) * vs,
                    )

                # -Y face
                if j == 0 or not grid[i, j - 1, k]:
                    _emit_quad(
                        corner + np.array([0, 0, 0]) * vs,
                        corner + np.array([1, 0, 0]) * vs,
                        corner + np.array([1, 0, 1]) * vs,
                        corner + np.array([0, 0, 1]) * vs,
                    )

                # +Y face
                if j == nj - 1 or not grid[i, j + 1, k]:
                    _emit_quad(
                        corner + np.array([0, 1, 0]) * vs,
                        corner + np.array([0, 1, 1]) * vs,
                        corner + np.array([1, 1, 1]) * vs,
                        corner + np.array([1, 1, 0]) * vs,
                    )

                # -Z face
                if k == 0 or not grid[i, j, k - 1]:
                    _emit_quad(
                        corner + np.array([0, 0, 0]) * vs,
                        corner + np.array([0, 1, 0]) * vs,
                        corner + np.array([1, 1, 0]) * vs,
                        corner + np.array([1, 0, 0]) * vs,
                    )

                # +Z face
                if k == nk - 1 or not grid[i, j, k + 1]:
                    _emit_quad(
                        corner + np.array([0, 0, 1]) * vs,
                        corner + np.array([1, 0, 1]) * vs,
                        corner + np.array([1, 1, 1]) * vs,
                        corner + np.array([0, 1, 1]) * vs,
                    )

    if not verts_list:
        return {
            "vertices": np.empty((0, 3), dtype=np.float64),
            "faces": np.empty((0, 3), dtype=np.int64),
            "manifold": False,
        }

    return {
        "vertices": np.array(verts_list, dtype=np.float64),
        "faces": np.array(faces_list, dtype=np.int64),
        "manifold": False,
    }


def topology_optimize(
    mesh: dict[str, Any],
    density: float = 0.5,
    resolution: int = 8,
    load_direction: list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    """Remove material based on surface exposure scoring.

    Voxelizes the mesh, scores each solid voxel by how many empty
    neighbors it has (surface exposure = structural importance),
    then keeps the top fraction determined by density.

    This is a simplified topology optimization: highly exposed voxels
    (more empty neighbors = more surface) are less structurally critical
    and get removed first. Interior voxels with all-solid neighbors
    score highest and are kept.

    Args:
        mesh: Input mesh dict.
        density: Fraction of solid voxels to keep (0.0–1.0).
            1.0 = keep all, 0.0 = minimum 1 voxel.
        resolution: Voxel grid resolution.
        load_direction: Optional [x,y,z] vector. Voxels aligned with
            this direction get a bonus to their importance score.

    Returns:
        Optimized mesh dict (manifold=False).
    """
    voxels = _voxelize_mesh(mesh, resolution)
    grid = voxels["grid"]
    ni, nj, nk = grid.shape

    # Score each solid voxel by number of solid neighbors (0-6)
    # More solid neighbors = more interior = more structurally important
    scores: list[tuple[float, int, int, int]] = []

    for i in range(ni):
        for j in range(nj):
            for k in range(nk):
                if not grid[i, j, k]:
                    continue

                # Count solid neighbors (higher = more interior = more important)
                solid_neighbors = 0
                for di, dj, dk in [
                    (-1, 0, 0), (1, 0, 0),
                    (0, -1, 0), (0, 1, 0),
                    (0, 0, -1), (0, 0, 1),
                ]:
                    ni2, nj2, nk2 = i + di, j + dj, k + dk
                    if 0 <= ni2 < ni and 0 <= nj2 < nj and 0 <= nk2 < nk:
                        if grid[ni2, nj2, nk2]:
                            solid_neighbors += 1

                importance = float(solid_neighbors)

                # Optional directional bonus
                if load_direction is not None:
                    ld = np.asarray(load_direction, dtype=np.float64)
                    ld_norm = np.linalg.norm(ld)
                    if ld_norm > 1e-12:
                        ld = ld / ld_norm
                        # Normalized position in grid
                        pos = np.array([
                            (i + 0.5) / ni,
                            (j + 0.5) / nj,
                            (k + 0.5) / nk,
                        ])
                        # Bonus: alignment with load direction
                        importance += abs(np.dot(pos, ld)) * 2.0

                # Tuple for deterministic sorting: (importance, i, j, k)
                scores.append((importance, i, j, k))

    total_solid = len(scores)
    if total_solid == 0:
        return _voxels_to_mesh(grid, voxels["origin"], voxels["voxel_size"])

    keep_count = max(1, math.ceil(density * total_solid))

    # Sort by importance descending, then by (i,j,k) ascending for determinism
    scores.sort(key=lambda s: (-s[0], s[1], s[2], s[3]))

    # Build new grid keeping top voxels
    new_grid = np.zeros_like(grid)
    for idx in range(keep_count):
        _, i, j, k = scores[idx]
        new_grid[i, j, k] = True

    return _voxels_to_mesh(new_grid, voxels["origin"], voxels["voxel_size"])


def lattice_infill(
    mesh: dict[str, Any],
    cell_size: float = 10.0,
    pattern: str = "grid",
    resolution: int = 8,
) -> dict[str, Any]:
    """Replace solid interior with a periodic lattice structure.

    Keeps surface voxels unconditionally as a shell, then fills the
    interior with a repeating lattice pattern. Two patterns available:
    grid (axis-aligned walls) and BCC (grid + body-center diagonals).

    Args:
        mesh: Input mesh dict.
        cell_size: Lattice cell edge length in mesh units (mm).
        pattern: "grid" or "bcc". Default "grid".
        resolution: Voxel grid resolution.

    Returns:
        Lattice-infilled mesh dict (manifold=False).
    """
    voxels = _voxelize_mesh(mesh, resolution)
    grid = voxels["grid"]
    ni, nj, nk = grid.shape

    # Identify surface voxels (solid with at least one empty neighbor)
    surface_mask = np.zeros_like(grid)
    for i in range(ni):
        for j in range(nj):
            for k in range(nk):
                if not grid[i, j, k]:
                    continue
                is_surface = False
                for di, dj, dk in [
                    (-1, 0, 0), (1, 0, 0),
                    (0, -1, 0), (0, 1, 0),
                    (0, 0, -1), (0, 0, 1),
                ]:
                    ni2, nj2, nk2 = i + di, j + dj, k + dk
                    if not (0 <= ni2 < ni and 0 <= nj2 < nj and 0 <= nk2 < nk):
                        is_surface = True
                        break
                    if not grid[ni2, nj2, nk2]:
                        is_surface = True
                        break
                surface_mask[i, j, k] = is_surface

    # Compute lattice period in voxel units
    period = max(1, round(cell_size / voxels["voxel_size"]))

    # Build lattice mask (only where original grid is solid)
    lattice_mask = np.zeros_like(grid)
    for i in range(ni):
        for j in range(nj):
            for k in range(nk):
                if not grid[i, j, k]:
                    continue
                keep = False
                # Grid pattern: keep if on any axis wall
                if i % period == 0 or j % period == 0 or k % period == 0:
                    keep = True
                # BCC pattern: also keep body-center posts
                if pattern == "bcc":
                    half = period // 2
                    if half > 0:
                        if (i % period == half and
                                j % period == half and
                                k % period == half):
                            keep = True
                if keep:
                    lattice_mask[i, j, k] = True

    result_grid = surface_mask | lattice_mask
    return _voxels_to_mesh(result_grid, voxels["origin"], voxels["voxel_size"])


def voronoi_structure(
    mesh: dict[str, Any],
    num_cells: int = 8,
    seed: int | None = None,
    resolution: int = 8,
) -> dict[str, Any]:
    """Generate organic cell walls via Voronoi tessellation.

    Places seed points inside the mesh, assigns each solid voxel to its
    nearest seed, then keeps only voxels at cell boundaries (where
    neighbors belong to different cells) plus surface voxels.

    Args:
        mesh: Input mesh dict.
        num_cells: Number of Voronoi cells. More cells = thinner walls.
        seed: RNG seed for reproducibility. Defaults to num_cells * 7919.
        resolution: Voxel grid resolution.

    Returns:
        Voronoi-structured mesh dict (manifold=False).
    """
    if seed is None:
        seed = num_cells * 7919

    voxels = _voxelize_mesh(mesh, resolution)
    grid = voxels["grid"]
    ni, nj, nk = grid.shape
    origin = voxels["origin"]
    vs = voxels["voxel_size"]

    # Collect solid voxel centers
    solid_indices = np.argwhere(grid)
    if len(solid_indices) == 0:
        return _voxels_to_mesh(grid, origin, vs)

    solid_centers = origin + (solid_indices + 0.5) * vs

    # Generate seed points inside the mesh
    rng = np.random.default_rng(seed)
    bbox = compute_bounding_box(mesh["vertices"])
    seeds_found: list[np.ndarray] = []
    max_attempts = num_cells * 50

    for _ in range(max_attempts):
        if len(seeds_found) >= num_cells:
            break
        candidate = bbox["min"] + rng.random(3) * bbox["size"]
        if point_in_mesh(candidate, mesh["vertices"], mesh["faces"]):
            seeds_found.append(candidate)

    if len(seeds_found) == 0:
        return _voxels_to_mesh(grid, origin, vs)

    seed_points = np.array(seeds_found, dtype=np.float64)

    # Assign each solid voxel to nearest seed (vectorized)
    # cell_ids shape: (num_solid,)
    diffs = solid_centers[:, np.newaxis, :] - seed_points[np.newaxis, :, :]
    dists = np.linalg.norm(diffs, axis=2)
    cell_ids = np.argmin(dists, axis=1)

    # Build cell assignment grid
    cell_grid = np.full((ni, nj, nk), -1, dtype=np.int32)
    for idx, (i, j, k) in enumerate(solid_indices):
        cell_grid[i, j, k] = cell_ids[idx]

    # Identify surface voxels
    surface_mask = np.zeros_like(grid)
    for i in range(ni):
        for j in range(nj):
            for k in range(nk):
                if not grid[i, j, k]:
                    continue
                for di, dj, dk in [
                    (-1, 0, 0), (1, 0, 0),
                    (0, -1, 0), (0, 1, 0),
                    (0, 0, -1), (0, 0, 1),
                ]:
                    ni2, nj2, nk2 = i + di, j + dj, k + dk
                    if not (0 <= ni2 < ni and 0 <= nj2 < nj and 0 <= nk2 < nk):
                        surface_mask[i, j, k] = True
                        break
                    if not grid[ni2, nj2, nk2]:
                        surface_mask[i, j, k] = True
                        break

    # Wall voxels: solid voxels with a neighbor in a different cell
    wall_mask = np.zeros_like(grid)
    for i in range(ni):
        for j in range(nj):
            for k in range(nk):
                if not grid[i, j, k]:
                    continue
                my_cell = cell_grid[i, j, k]
                for di, dj, dk in [
                    (-1, 0, 0), (1, 0, 0),
                    (0, -1, 0), (0, 1, 0),
                    (0, 0, -1), (0, 0, 1),
                ]:
                    ni2, nj2, nk2 = i + di, j + dj, k + dk
                    if 0 <= ni2 < ni and 0 <= nj2 < nj and 0 <= nk2 < nk:
                        if grid[ni2, nj2, nk2] and cell_grid[ni2, nj2, nk2] != my_cell:
                            wall_mask[i, j, k] = True
                            break

    result_grid = wall_mask | surface_mask
    return _voxels_to_mesh(result_grid, origin, vs)
