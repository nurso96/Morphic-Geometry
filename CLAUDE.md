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
Natural Language → Semantic Parser → Constraint Graph Engine → Collapse Function → Geometry/Toolpath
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
├── parser.py         # NL → constraint extraction (structured, not LLM-dependent)
├── collapse/
│   ├── __init__.py
│   ├── primitives.py # Primitive geometry generators (box, cylinder, sphere)
│   ├── boolean.py    # Boolean mesh operations (union, subtract, intersect)
│   ├── extrude.py    # Profile extrusion and revolution
│   └── solver.py     # Constraint → geometry resolver (orchestrates everything)
├── interface.py      # Interface contracts between forked fields
├── log.py            # Constraint log (append-only, YAML serialization)
└── manifest.py       # Manufacturing target declarations
tests/
├── test_field.py
├── test_constraints.py
├── test_collapse.py
├── test_boolean.py
├── test_extrude.py
├── test_solver.py
└── test_log.py
```

## Rules
- NO mutable geometry state. Fields hold constraints, not shapes.
- Collapse is a PURE FUNCTION: same constraints + same target = same geometry every time.
- All constraints are append-only with retraction support (soft delete, not mutation).
- Every public function needs a docstring explaining the morphic concept it implements.
- Tests must prove statelessness — collapsing twice from the same constraints must produce identical output.
- Boolean operations accept and return the standard mesh dict format: {"vertices": ndarray, "faces": ndarray, "manifold": bool}
- The solver resolves constraints in dependency order: CLASS first, then DIMENSION, then FEATURE (booleans), then MODIFIER
