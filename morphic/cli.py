"""Command-line interface — the user-facing entry point for Morphic Geometry.

Wires together the parser, solver, exporters, and validators into a single
command: describe geometry in English, get a file on disk.

Usage:
    python -m morphic "a 50mm cube with a 10mm hole"
    morphic "a cylinder 30mm diameter 100mm tall" --preview --output part.stl
    morphic "a 50mm cube" --format yaml --output constraints.yaml
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path
from typing import Any


def _slugify(text: str) -> str:
    """Convert a description to a filesystem-safe filename slug."""
    slug = re.sub(r"[^\w\s-]", "", text.lower())
    slug = re.sub(r"[\s_-]+", "_", slug).strip("_")
    return slug[:60] or "morphic_output"


def _format_number(n: float) -> str:
    """Format a number with commas for display."""
    if n == int(n):
        return f"{int(n):,}"
    return f"{n:,.1f}"


def _compute_volume(mesh: dict[str, Any]) -> float:
    """Compute signed volume of a triangle mesh via divergence theorem."""
    import numpy as np

    verts = mesh["vertices"]
    faces = mesh["faces"]
    total = 0.0
    for face in faces:
        v0 = verts[face[0]]
        v1 = verts[face[1]]
        v2 = verts[face[2]]
        total += np.dot(v0, np.cross(v1, v2))
    return abs(total) / 6.0


def main(argv: list[str] | None = None) -> int:
    """Run the Morphic Geometry CLI.

    Parses command-line arguments, processes the geometry description,
    and produces output files. Returns 0 on success, 1 on error.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        Exit code: 0 = success, 1 = error.
    """
    parser = argparse.ArgumentParser(
        prog="morphic",
        description="Morphic Geometry — natural language to 3D geometry",
    )
    parser.add_argument(
        "description",
        help="Natural language geometry description",
    )
    parser.add_argument(
        "-o", "--output",
        help="Output file path (default: ./morphic_output/<slug>.<format>)",
    )
    parser.add_argument(
        "--format",
        choices=["stl", "gcode", "yaml"],
        default="stl",
        help="Output format (default: stl)",
    )
    parser.add_argument(
        "--printer",
        help="Printer profile for manufacturing validation (e.g. fdm_generic, sla_generic)",
    )
    parser.add_argument(
        "--preview",
        action="store_true",
        help="Generate an HTML 3D preview file",
    )
    parser.add_argument(
        "--semantic",
        action="store_true",
        help="Use LLM-powered semantic parser (requires ANTHROPIC_API_KEY)",
    )
    parser.add_argument(
        "--api-key",
        help="Anthropic API key (or set ANTHROPIC_API_KEY env var)",
    )
    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        help="Show constraint graph details",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress all output except errors",
    )

    args = parser.parse_args(argv)

    def _print(*a: Any, **kw: Any) -> None:
        if not args.quiet:
            print(*a, **kw)

    _print("Morphic Geometry v0.1")
    _print("\u2501" * 20)

    # Step 1: Parse
    _print(f'Parsing: "{args.description}"')
    parser_used = "regex"

    try:
        if args.semantic:
            from morphic.semantic import semantic_parse
            import os

            api_key = args.api_key or os.environ.get("ANTHROPIC_API_KEY")
            field = semantic_parse(args.description, api_key=api_key)
            parser_used = "semantic (Claude)" if api_key else "regex (no API key)"
        else:
            from morphic.parser import parse

            field = parse(args.description)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1

    _print(f"Parser: {parser_used}")

    # Display extracted constraints
    active = field.graph.active_constraints()
    _print("Constraints extracted:")
    for c in active:
        params = c.params_dict
        if c.kind.name == "CLASS":
            _print(f"  \u25cf CLASS: {params.get('value', '?')}")
        elif c.kind.name == "DIMENSION":
            dim_parts = [f"{k}={v}mm" for k, v in sorted(params.items())]
            _print(f"  \u25cf DIMENSION: {', '.join(dim_parts)}")
        elif c.kind.name == "FEATURE":
            kind = params.get("kind", "?")
            detail = ", ".join(f"{k}={v}" for k, v in sorted(params.items()) if k != "kind")
            _print(f"  \u25cf FEATURE: {kind}, {detail}")
        elif c.kind.name == "OPTIMIZATION":
            kind = params.get("kind", "?")
            detail = ", ".join(f"{k}={v}" for k, v in sorted(params.items()) if k != "kind")
            _print(f"  \u25cf OPTIMIZATION: {kind}, {detail}")
        elif args.verbose:
            _print(f"  \u25cf {c.kind.name}: {params}")

    # Step 2: Manufacturing validation
    if args.printer:
        from morphic.manifest import PROFILES, validate

        profile = PROFILES.get(args.printer)
        if profile is None:
            available = ", ".join(sorted(PROFILES.keys()))
            print(f"Error: Unknown printer profile '{args.printer}'. Available: {available}", file=sys.stderr)
            return 1

    # Step 3: Collapse
    _print("Collapsing...", end=" ", flush=True)
    t0 = time.monotonic()

    if args.format == "gcode":
        from morphic.manifest import PROFILES

        profile = PROFILES.get(args.printer, PROFILES["fdm_generic"]) if args.printer else PROFILES["fdm_generic"]
        result = field.collapse({
            "type": "gcode",
            "profile": profile,
        })
        elapsed = time.monotonic() - t0
        _print(f"done ({elapsed:.1f}s)")

        # Output gcode
        output_path = _resolve_output(args, "gcode")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(result["gcode"])

        _print(f"G-code lines: {len(result['gcode'].splitlines())}")
        _print(f"Saved: {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")
        return 0

    if args.format == "yaml":
        from morphic import log

        output_path = _resolve_output(args, "yaml")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        log.save(field, output_path)

        elapsed = time.monotonic() - t0
        _print(f"done ({elapsed:.1f}s)")
        _print(f"Constraints: {len(active)}")
        _print(f"Saved: {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")
        return 0

    # Default: STL
    mesh = field.collapse({"type": "mesh"})
    elapsed = time.monotonic() - t0
    _print(f"done ({elapsed:.1f}s)")

    # Mesh stats
    from morphic.collapse.mesh import compute_bounding_box, mesh_stats

    stats = mesh_stats(mesh["vertices"], mesh["faces"])
    bbox = stats["bbox"]

    _print("Mesh stats:")
    _print(f"  Vertices: {stats['vertex_count']}")
    _print(f"  Faces: {stats['face_count']}")
    if bbox is not None:
        size = bbox["size"]
        _print(f"  Dimensions: {size[0]:.1f} \u00d7 {size[1]:.1f} \u00d7 {size[2]:.1f} mm")

    volume = _compute_volume(mesh)
    _print(f"  Volume: {_format_number(volume)} mm\u00b3")
    _print(f"  Manifold: {'Yes' if mesh.get('manifold', False) else 'No'}")

    # Manufacturing validation (after collapse so we have the mesh)
    if args.printer:
        from morphic.manifest import PROFILES, validate

        profile = PROFILES[args.printer]
        warnings = validate(mesh, profile)
        if warnings:
            _print(f"Manufacturing validation ({profile.name}):")
            for w in warnings:
                icon = "\u26a0" if w.severity == "warning" else "\u2716" if w.severity == "error" else "\u2139"
                _print(f"  {icon} [{w.severity}] {w.message}")
        else:
            _print(f"Manufacturing validation ({profile.name}): \u2714 all clear")

    # Export STL
    from morphic.collapse.stl import export_stl

    output_path = _resolve_output(args, "stl")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_stl(mesh, output_path)
    _print(f"Saved: {output_path} ({output_path.stat().st_size / 1024:.1f} KB)")

    # Preview
    if args.preview:
        from morphic.preview import generate_preview

        preview_path = output_path.with_suffix(".html")
        generate_preview(mesh, str(preview_path), title=args.description)
        _print(f"Preview: {preview_path}")

    return 0


def _resolve_output(args: argparse.Namespace, ext: str) -> Path:
    """Determine the output file path from args and format."""
    if args.output:
        return Path(args.output)
    slug = _slugify(args.description)
    return Path("morphic_output") / f"{slug}.{ext}"


if __name__ == "__main__":
    sys.exit(main())
