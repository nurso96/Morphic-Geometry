"""Morphic Geometry — browser-based 3D preview generator.

Preview is a non-destructive visualization of collapsed geometry. The morphic
field holds no shape — geometry only exists when collapsed from constraints.
This module captures that transient collapsed state and encodes it into a
self-contained HTML file that any browser can open, with no server, no build
step, and no dependencies beyond a CDN link.

The generated file embeds vertex and face data inline as JavaScript arrays,
loads Three.js from cdnjs.cloudflare.com, and constructs a live WebGL scene
with orbit controls, lighting, a grid reference, and a stats overlay showing
mesh dimensions derived from the bounding box.

This is visualization only. The original morphic field is unchanged by
calling generate_preview — the collapsed mesh passed in is read-only here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from morphic.collapse.mesh import compute_bounding_box


def generate_preview(
    mesh: dict[str, Any],
    output_path: str,
    title: str = "Morphic Preview",
) -> None:
    """Generate a self-contained HTML file that renders the mesh in a 3D viewer.

    Embeds the vertex and face data as inline JavaScript arrays, loads Three.js
    and OrbitControls from the cdnjs CDN, and produces a scene with ambient and
    directional lighting, orbit controls, a grid helper, and a stats overlay
    showing vertex count, face count, and bounding box dimensions.

    This is a pure visualization step. The mesh dict is not modified. Calling
    this function twice on the same mesh produces identical HTML output.

    Args:
        mesh: Standard morphic mesh dict with keys:
            - "vertices": ndarray of shape (N, 3), float64 vertex positions
            - "faces": ndarray of shape (M, 3), int64 triangle indices
            - "manifold": bool indicating whether the mesh is watertight
        output_path: Absolute or relative path where the HTML file will be written.
            Parent directories are created automatically.
        title: Page title shown in the browser tab and as the scene heading.

    Raises:
        ValueError: If the mesh has no vertices.
    """
    vertices: np.ndarray = mesh["vertices"]
    faces: np.ndarray = mesh["faces"]

    if len(vertices) == 0:
        raise ValueError("Cannot generate preview of a mesh with no vertices")

    bbox = compute_bounding_box(vertices)
    size = bbox["size"]
    center = (bbox["min"] + bbox["max"]) * 0.5

    vertex_count = len(vertices)
    face_count = len(faces)

    # Flat float arrays embedded as JSON arrays for Three.js BufferGeometry
    flat_vertices: list[float] = vertices.ravel().tolist()
    flat_indices: list[int] = faces.ravel().astype(int).tolist()

    # Camera distance: fit the longest diagonal with a margin factor
    diagonal = float(np.linalg.norm(size))
    camera_distance = max(diagonal * 1.8, 10.0)

    # Stats panel text
    size_x = f"{size[0]:.2f}"
    size_y = f"{size[1]:.2f}"
    size_z = f"{size[2]:.2f}"
    manifold_text = "yes" if mesh.get("manifold", False) else "no"

    html = _build_html(
        title=title,
        flat_vertices=flat_vertices,
        flat_indices=flat_indices,
        center_x=float(center[0]),
        center_y=float(center[1]),
        center_z=float(center[2]),
        camera_distance=camera_distance,
        vertex_count=vertex_count,
        face_count=face_count,
        size_x=size_x,
        size_y=size_y,
        size_z=size_z,
        manifold_text=manifold_text,
        diagonal=diagonal,
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")


def _build_html(
    *,
    title: str,
    flat_vertices: list[float],
    flat_indices: list[int],
    center_x: float,
    center_y: float,
    center_z: float,
    camera_distance: float,
    vertex_count: int,
    face_count: int,
    size_x: str,
    size_y: str,
    size_z: str,
    manifold_text: str,
    diagonal: float,
) -> str:
    """Assemble the full HTML document string.

    All geometry is inlined. No external files are referenced except the
    Three.js and OrbitControls scripts loaded from cdnjs.cloudflare.com.

    Args:
        title: Page and overlay heading.
        flat_vertices: Flat list of floats [x0, y0, z0, x1, ...].
        flat_indices: Flat list of ints [f0a, f0b, f0c, f1a, ...].
        center_x, center_y, center_z: Bounding-box center for camera target.
        camera_distance: Initial camera distance from center.
        vertex_count: Number of vertices (for stats overlay).
        face_count: Number of triangular faces (for stats overlay).
        size_x, size_y, size_z: Bounding box dimension strings (mm).
        manifold_text: "yes" or "no" for manifold status.
        diagonal: Bounding-box diagonal length (for grid sizing).

    Returns:
        Complete HTML document as a string.
    """
    # Serialize geometry data as compact JSON arrays
    vertices_json = json.dumps(flat_vertices)
    indices_json = json.dumps(flat_indices)

    # Grid size: round up diagonal to a nice multiple
    grid_size = max(int(diagonal * 2.0), 20)
    grid_divisions = min(max(int(grid_size / 10), 4), 40)

    escaped_title = title.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{escaped_title}</title>
  <style>
    * {{
      margin: 0;
      padding: 0;
      box-sizing: border-box;
    }}
    body {{
      background: #1a1a2e;
      overflow: hidden;
      font-family: "Courier New", Courier, monospace;
    }}
    canvas {{
      display: block;
    }}
    #stats {{
      position: fixed;
      top: 16px;
      left: 16px;
      background: rgba(0, 0, 0, 0.65);
      color: #cccccc;
      padding: 12px 16px;
      border-radius: 6px;
      border: 1px solid rgba(255, 255, 255, 0.1);
      font-size: 12px;
      line-height: 1.8;
      pointer-events: none;
      min-width: 200px;
    }}
    #stats h2 {{
      font-size: 13px;
      color: #8888ff;
      margin-bottom: 8px;
      letter-spacing: 0.08em;
      text-transform: uppercase;
    }}
    #stats .label {{
      color: #888888;
    }}
    #stats .value {{
      color: #eeeeee;
    }}
    #controls-hint {{
      position: fixed;
      bottom: 14px;
      left: 50%;
      transform: translateX(-50%);
      background: rgba(0, 0, 0, 0.55);
      color: #666677;
      padding: 6px 14px;
      border-radius: 4px;
      font-size: 11px;
      pointer-events: none;
      letter-spacing: 0.05em;
    }}
  </style>
</head>
<body>
  <div id="stats">
    <h2>{escaped_title}</h2>
    <div><span class="label">Vertices:&nbsp;</span><span class="value">{vertex_count}</span></div>
    <div><span class="label">Faces:&nbsp;&nbsp;&nbsp;</span><span class="value">{face_count}</span></div>
    <div><span class="label">Size X:&nbsp;&nbsp;</span><span class="value">{size_x} mm</span></div>
    <div><span class="label">Size Y:&nbsp;&nbsp;</span><span class="value">{size_y} mm</span></div>
    <div><span class="label">Size Z:&nbsp;&nbsp;</span><span class="value">{size_z} mm</span></div>
    <div><span class="label">Manifold:</span><span class="value">&nbsp;{manifold_text}</span></div>
  </div>
  <div id="controls-hint">Left-drag: rotate &nbsp;|&nbsp; Right-drag: pan &nbsp;|&nbsp; Scroll: zoom</div>

  <!-- Three.js r128 from cdnjs -->
  <script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
  <!-- OrbitControls (three.js r128) -->
  <script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>

  <script>
    // ── Embedded mesh data ───────────────────────────────────────────────────
    const vertexData = {vertices_json};
    const indexData  = {indices_json};

    // ── Scene setup ──────────────────────────────────────────────────────────
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x1a1a2e);

    const camera = new THREE.PerspectiveCamera(
      45,
      window.innerWidth / window.innerHeight,
      0.01,
      1e6
    );

    const renderer = new THREE.WebGLRenderer({{ antialias: true }});
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.shadowMap.enabled = true;
    document.body.appendChild(renderer.domElement);

    // ── Orbit controls ───────────────────────────────────────────────────────
    const controls = new THREE.OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor  = 0.08;
    controls.screenSpacePanning = true;
    controls.minDistance = 0.1;
    controls.maxDistance = 1e5;
    controls.target.set({center_x}, {center_y}, {center_z});

    // ── Camera position ──────────────────────────────────────────────────────
    const camDist = {camera_distance:.4f};
    camera.position.set(
      {center_x} + camDist * 0.6,
      {center_y} + camDist * 0.5,
      {center_z} + camDist * 0.8
    );
    camera.lookAt({center_x}, {center_y}, {center_z});

    // ── Lighting ─────────────────────────────────────────────────────────────
    const ambient = new THREE.AmbientLight(0xffffff, 0.35);
    scene.add(ambient);

    const sun = new THREE.DirectionalLight(0xffffff, 0.9);
    sun.position.set(camDist, camDist * 1.5, camDist * 0.7);
    sun.castShadow = true;
    scene.add(sun);

    const fill = new THREE.DirectionalLight(0xaaaaff, 0.25);
    fill.position.set(-camDist, camDist * 0.3, -camDist * 0.5);
    scene.add(fill);

    const rim = new THREE.DirectionalLight(0xffffff, 0.15);
    rim.position.set(0, -camDist, 0);
    scene.add(rim);

    // ── Mesh geometry ────────────────────────────────────────────────────────
    const geometry = new THREE.BufferGeometry();

    const positions = new Float32Array(vertexData);
    geometry.setAttribute(
      "position",
      new THREE.BufferAttribute(positions, 3)
    );

    const indices = new Uint32Array(indexData);
    geometry.setIndex(new THREE.BufferAttribute(indices, 1));

    // Compute vertex normals from face winding for smooth shading
    geometry.computeVertexNormals();

    const material = new THREE.MeshPhongMaterial({{
      color: 0xcccccc,
      specular: 0x333344,
      shininess: 32,
      side: THREE.DoubleSide,
    }});

    const solidMesh = new THREE.Mesh(geometry, material);
    solidMesh.castShadow    = true;
    solidMesh.receiveShadow = true;
    scene.add(solidMesh);

    // Wireframe overlay (subtle, shows topology)
    const wireMat = new THREE.MeshBasicMaterial({{
      color: 0x3333aa,
      wireframe: true,
      transparent: true,
      opacity: 0.08,
    }});
    const wireMesh = new THREE.Mesh(geometry, wireMat);
    scene.add(wireMesh);

    // ── Grid helper ──────────────────────────────────────────────────────────
    const gridSize  = {grid_size};
    const gridDivs  = {grid_divisions};
    const grid = new THREE.GridHelper(gridSize, gridDivs, 0x333355, 0x222244);
    grid.position.y = {center_y} - {float(size_y) / 2.0 if size_y != '0.00' else 0:.4f};
    scene.add(grid);

    // ── Axes helper (small, near origin) ─────────────────────────────────────
    const axesSize = Math.max(gridSize / gridDivs * 2, 1);
    const axes = new THREE.AxesHelper(axesSize);
    scene.add(axes);

    // ── Resize handling ───────────────────────────────────────────────────────
    window.addEventListener("resize", () => {{
      camera.aspect = window.innerWidth / window.innerHeight;
      camera.updateProjectionMatrix();
      renderer.setSize(window.innerWidth, window.innerHeight);
    }});

    // ── Render loop ───────────────────────────────────────────────────────────
    function animate() {{
      requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    }}
    animate();
  </script>
</body>
</html>"""
