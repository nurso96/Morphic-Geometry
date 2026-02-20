# Morphic Geometry

## What This Is
A stateless natural-language geometric computation engine. Geometry does not exist until language summons it. There is no traditional CAD kernel — no persistent B-Rep, no stored meshes, no mutable state.

## Core Concepts
- **Morphic Field (Ω)** — a stateless void that contains all possible geometry. It accumulates constraints but holds no shape.
- **Constraint Graph** — a DAG of geometric constraints extracted from natural language. This IS the "CAD file."
- **Collapse** — the moment a constrained field is forced into a concrete geometric representation (mesh, B-Rep, toolpath) based on a materialization target.
- **Fork** — duplicating a field before collapse to create multi-part assemblies. Forks reference each other via interface contracts, not shared geometry.

## Architecture
```
Natural Language → Parser → Constraint Graph Engine → Collapse Function → Mesh → STL Export
                                                                        ↓
                                                              Manufacturing Validation
                                                                        ↓
                                                     Collapse(target=gcode) → Slicer → Toolpath → G-code
                                                                              (STL never exists)
```

## Tech Stack
- Python 3.11+
- No external CAD kernel dependencies (no OCC, no CadQuery, no trimesh for core logic)
- NumPy for math only
- We build our OWN collapse functions from scratch
- pytest for testing

## Project Structure
```
morphic/
├── field.py          # MorphicField class — the Ω primitive
├── constraints.py    # Constraint types, constraint graph (DAG)
├── parser.py         # NL → constraint extraction (regex-based, no LLM)
├── manifest.py       # Printer profiles, manufacturing validation
├── interface.py      # Interface contracts, Assembly class, multi-part systems
├── cli.py            # CLI entry point — python -m morphic "description"
├── preview.py        # HTML 3D preview generator (Three.js, self-contained)
├── semantic.py       # LLM semantic parser (optional, falls back to regex)
├── __main__.py       # Module entry point for python -m morphic
├── collapse/
│   ├── __init__.py
│   ├── primitives.py # Primitive geometry generators (box, cylinder, sphere)
│   ├── boolean.py    # Boolean mesh operations (union, subtract, intersect)
│   ├── extrude.py    # Profile extrusion and revolution
│   ├── solver.py     # Constraint → geometry resolver (orchestrates everything)
│   ├── mesh.py       # Mesh utilities (degenerate removal, bbox, optimization)
│   ├── stl.py        # Binary STL exporter (pure Python, computed normals)
│   ├── transform.py  # Mesh transforms (translate, rotate, mirror, scale)
│   ├── slicer.py     # Mesh slicer (plane-triangle intersection, contour chaining)
│   ├── toolpath.py   # Toolpath generation, G-code emission, arc detection (G2/G3)
│   └── generative.py # Generative collapse (topology optimization, lattice infill, Voronoi)
├── log.py            # Constraint log (append-only, YAML serialization)
└── manifest.py       # Manufacturing target declarations
tests/
├── test_field.py
├── test_constraints.py
├── test_collapse.py
├── test_boolean.py
├── test_extrude.py
├── test_solver.py
├── test_mesh_utils.py
├── test_stl.py
├── test_parser.py
├── test_manifest.py
├── test_e2e.py
├── test_transform.py
├── test_interface.py
├── test_slicer.py
├── test_toolpath.py
├── test_log.py
├── test_generative.py
├── test_cli.py
├── test_preview.py
└── test_semantic.py
```

## Rules
- NO mutable geometry state. Fields hold constraints, not shapes.
- Collapse is a PURE FUNCTION: same constraints + same target = same geometry every time.
- All constraints are append-only with retraction support (soft delete, not mutation).
- Every public function needs a docstring explaining the morphic concept it implements.
- Tests must prove statelessness — collapsing twice from the same constraints must produce identical output.
- Boolean operations accept and return the standard mesh dict format: {"vertices": ndarray, "faces": ndarray, "manifold": bool}
- The solver resolves constraints in dependency order: CLASS first, then DIMENSION, then FEATURE (booleans), then MODIFIER, then OPTIMIZATION
- Parser converts all units to mm internally
- STL export uses binary format (not ASCII) for file size efficiency
- Manufacturing validation returns warnings, never silently modifies geometry
- Assembly fields collapse independently — no field knows about any other field's geometry
- Interface contracts are relational constraints, not geometric dependencies
- Mesh transforms are pure functions — they never modify the input mesh
- Collapse(target=gcode) goes directly from constraints to G-code — the STL never exists
- Circular contours emit G2/G3 arc commands, not linearized G1 segments
- G-code extrusion uses volumetric calculation: cross-section area / filament area * distance
- Generative collapse (topology/lattice/voronoi) uses deterministic voxelization — no unseeded RNG, tie-breaking by grid index
- Voxel-based outputs return manifold=False (consistent with boolean ops)
- Default voxel resolution=8 for fast iteration; resolution=16-20 for production quality
- CLI is a thin orchestration layer — no new state, no mutation, just wires existing pure functions to I/O
- Preview generates self-contained HTML — no server dependencies, Three.js loaded from CDN
- Semantic parser is optional — regex parser is always the first attempt, LLM is fallback only
- The Anthropic SDK is a soft dependency — conditional import, helpful error if missing
