# Morphic Geometry

A stateless natural-language geometric computation engine. Geometry does not exist until language summons it. There is no traditional CAD kernel — no persistent B-Rep, no stored meshes, no mutable state. Natural language in, constraints accumulated, geometry collapsed on demand.

## Quick Start

```bash
pip install -e .
morphic "a 50mm cube"
```

This writes `output.stl` to the current directory.

## CLI Examples

```bash
# Basic primitives
morphic "a 30mm sphere"
morphic "a cylinder 40mm diameter 80mm tall"

# Features
morphic "a 60x40x20mm box with a 10mm hole through the center"
morphic "a 50mm cube with a 15mm boss on top"
morphic "a 80x30x25mm block with a 12mm wide slot"

# Optimizations
morphic "a 100mm cube with topology optimization"
morphic "a 60mm cylinder with lattice infill"
morphic "a 50x50x50mm box with voronoi structure"

# Output formats
morphic "a 40mm cube" --output model.stl
morphic "a 30mm cylinder 60mm tall" --output part.gcode
morphic "a 50mm sphere" --output constraints.yaml

# Printer profiles
morphic "a 60mm cube" --profile fdm_generic
morphic "a 20mm ring" --profile sla_generic
morphic "a 200mm bracket" --profile large_fdm

# 3D preview (opens in browser)
morphic "a 50mm cube with a 20mm hole" --preview

# LLM-powered parsing (requires: pip install morphic-geometry[semantic])
morphic "make something roughly the size of a coffee mug" --semantic
```

### Sample Output

```
Morphic Geometry
----------------
Input: "a 60x40x20mm box with a 10mm hole through the center"
Constraints: CLASS=box, DIMENSION=60x40x20mm, FEATURE=hole(diameter=10mm)
Collapse target: stl
Vertices: 144  Faces: 96  Manifold: True
Warnings: none
Written: output.stl (7.3 KB)
```

## Available Shapes

| Shape | Example phrase |
|-------|---------------|
| box / cube | "a 50mm cube", "a 60x40x20mm box" |
| cylinder | "a cylinder 30mm diameter 60mm tall" |
| sphere | "a 25mm sphere" |

## Available Features

| Feature | Example phrase |
|---------|---------------|
| hole | "with a 10mm hole through the center" |
| slot | "with a 12mm wide slot" |
| boss | "with a 15mm boss on top" |

## Available Optimizations

| Optimization | Keyword | Description |
|-------------|---------|-------------|
| Topology | `topology` | Lightweight material removal preserving load paths |
| Lattice | `lattice` | Grid or BCC internal structure |
| Voronoi | `voronoi` | Voronoi cell decomposition for organic infill |

## Printer Profiles

| Profile | Description |
|---------|-------------|
| `fdm_generic` | Standard FDM / FFF printer (default) |
| `sla_generic` | Resin SLA/MSLA printer |
| `large_fdm` | Large-format FDM (Voron, RatRig, etc.) |

Pass a profile with `--profile <name>`. Profiles control layer height, nozzle diameter, print speed, and manufacturing validation thresholds.

## Output Formats

| Format | Flag | Notes |
|--------|------|-------|
| STL | `--output file.stl` | Binary STL, default output |
| G-code | `--output file.gcode` | Direct constraint-to-toolpath, no intermediate STL |
| YAML | `--output file.yaml` | Serialized constraint graph |

## Flags

| Flag | Description |
|------|-------------|
| `--output PATH` | Output file path (extension determines format) |
| `--profile NAME` | Printer profile for G-code and validation |
| `--preview` | Open a self-contained 3D HTML preview in the browser |
| `--semantic` | Enable LLM-powered parsing as fallback (requires `anthropic` package) |

## Architecture

Natural language in, constraints out, geometry collapsed on demand. No C++ kernels. No OpenCASCADE. No Parasolid. Pure Python + numpy.

```
Natural Language
      |
      v
   Parser (regex-based; LLM fallback if --semantic)
      |
      v
 Constraint Graph (append-only DAG — this IS the CAD file)
      |
      v
  Collapse Function (pure: same constraints + target = same geometry)
      |
      +---> Mesh ---> STL
      |
      +---> Slicer ---> Toolpath ---> G-code  (STL never exists)
      |
      +---> YAML (constraint graph serialization)
```

The `MorphicField` (Ω) is a stateless void. It accumulates constraints but holds no shape. Collapse is a pure function — idempotent and deterministic. Collapsing the same field twice produces byte-identical output.

## Phase History

- Phase 1: MorphicField, constraint engine, primitive collapse (box, cylinder, sphere)
- Phase 2: Boolean collapse, profile extrusion, constraint solver
- Phase 3: STL export, NL parser, manufacturing manifest, end-to-end pipeline
- Phase 4: Interface contracts, assembly system, mesh transforms
- Phase 5: Manufacturing collapse, direct-to-toolpath, G-code generation
- Phase 6: Generative collapse — topology optimization, lattice infill, Voronoi structures
- Phase 7: CLI, 3D preview, semantic (LLM) parser
