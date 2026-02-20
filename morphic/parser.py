"""Natural language parser — English text to geometric constraints.

Regex-based extraction that converts human descriptions into the
structured constraints the morphic field understands. No LLM dependency —
patterns are deterministic and testable.

Supported patterns:
    "a 50mm cube" → CLASS=box, DIMENSION width=50, height=50, depth=50
    "a box 30mm wide 20mm tall 10mm deep" → CLASS=box + DIMENSION params
    "a cylinder 30mm diameter 100mm tall" → CLASS=cylinder + DIMENSION params
    "a sphere with 25mm radius" → CLASS=sphere + DIMENSION radius=25
    "with a 10mm hole on the top" → FEATURE kind=hole, diameter=10, face=top

All dimensions are converted to millimeters internally.
"""

from __future__ import annotations

import re
from typing import Any

from morphic.constraints import ConstraintKind
from morphic.field import MorphicField


# Unit conversion factors → mm
_UNIT_TO_MM: dict[str, float] = {
    "mm": 1.0,
    "millimeter": 1.0,
    "millimeters": 1.0,
    "cm": 10.0,
    "centimeter": 10.0,
    "centimeters": 10.0,
    "m": 1000.0,
    "meter": 1000.0,
    "meters": 1000.0,
    "in": 25.4,
    "inch": 25.4,
    "inches": 25.4,
    "ft": 304.8,
    "foot": 304.8,
    "feet": 304.8,
}

# Number + optional unit pattern
_NUM_UNIT = r"(\d+(?:\.\d+)?)\s*(mm|cm|m|in|inch|inches|ft|foot|feet|millimeters?|centimeters?|meters?)?"


def _to_mm(value_str: str, unit_str: str | None) -> float:
    """Convert a numeric string with optional unit to millimeters.

    Args:
        value_str: The numeric part (e.g. "50").
        unit_str: The unit part (e.g. "mm", "in", None).

    Returns:
        Value in millimeters. Assumes mm if no unit given.
    """
    value = float(value_str)
    if unit_str is None or unit_str.strip() == "":
        return value  # default to mm
    unit = unit_str.strip().lower()
    factor = _UNIT_TO_MM.get(unit, 1.0)
    return value * factor


def parse(text: str) -> MorphicField:
    """Parse a natural language geometry description into a MorphicField.

    Scans the input text for shape class, dimension, and feature patterns.
    Returns a fully constrained field ready for collapse.

    Args:
        text: English description of desired geometry.

    Returns:
        MorphicField with extracted constraints applied.

    Raises:
        ValueError: If no recognizable shape is found in the text.
    """
    text_lower = text.lower().strip()
    field = MorphicField()

    # Try each shape parser in order
    if _parse_cube(text_lower, field):
        pass
    elif _parse_box(text_lower, field):
        pass
    elif _parse_cylinder(text_lower, field):
        pass
    elif _parse_sphere(text_lower, field):
        pass
    else:
        raise ValueError(f"Could not parse shape from: {text!r}")

    # Parse features (applied after base shape)
    _parse_features(text_lower, field)

    # Parse optimizations (applied after features)
    _parse_optimizations(text_lower, field)

    return field


def _parse_cube(text: str, field: MorphicField) -> bool:
    """Match 'a 50mm cube' or 'cube 50mm'."""
    pattern = re.compile(
        rf"(?:a\s+)?{_NUM_UNIT}\s+cube|cube\s+{_NUM_UNIT}",
        re.IGNORECASE,
    )
    m = pattern.search(text)
    if not m:
        return False

    # Groups 1,2 from first alternative, groups 3,4 from second
    val_str = m.group(1) or m.group(3)
    unit_str = m.group(2) or m.group(4)
    size = _to_mm(val_str, unit_str)

    field.describe(ConstraintKind.CLASS, value="box")
    field.describe(ConstraintKind.DIMENSION, width=size, height=size, depth=size)
    return True


def _parse_box(text: str, field: MorphicField) -> bool:
    """Match 'a box 30mm wide 20mm tall 10mm deep' or similar."""
    if "box" not in text:
        return False

    field.describe(ConstraintKind.CLASS, value="box")

    dims: dict[str, float] = {}

    # Width patterns
    w_match = re.search(rf"{_NUM_UNIT}\s+wide", text)
    if w_match:
        dims["width"] = _to_mm(w_match.group(1), w_match.group(2))

    # Height patterns
    h_match = re.search(rf"{_NUM_UNIT}\s+(?:tall|high)", text)
    if h_match:
        dims["height"] = _to_mm(h_match.group(1), h_match.group(2))

    # Depth patterns
    d_match = re.search(rf"{_NUM_UNIT}\s+deep", text)
    if d_match:
        dims["depth"] = _to_mm(d_match.group(1), d_match.group(2))

    # "width x height x depth" pattern
    xyz_match = re.search(
        rf"{_NUM_UNIT}\s*[x\u00d7]\s*{_NUM_UNIT}\s*[x\u00d7]\s*{_NUM_UNIT}",
        text,
    )
    if xyz_match and not dims:
        dims["width"] = _to_mm(xyz_match.group(1), xyz_match.group(2))
        dims["height"] = _to_mm(xyz_match.group(3), xyz_match.group(4))
        dims["depth"] = _to_mm(xyz_match.group(5), xyz_match.group(6))

    if dims:
        field.describe(ConstraintKind.DIMENSION, **dims)

    return True


def _parse_cylinder(text: str, field: MorphicField) -> bool:
    """Match cylinder descriptions with diameter/radius and height."""
    if "cylinder" not in text:
        return False

    field.describe(ConstraintKind.CLASS, value="cylinder")

    dims: dict[str, float] = {}

    # Diameter
    diam_match = re.search(rf"{_NUM_UNIT}\s+diameter", text)
    if diam_match:
        diameter = _to_mm(diam_match.group(1), diam_match.group(2))
        dims["radius"] = diameter / 2.0

    # Radius
    rad_match = re.search(rf"{_NUM_UNIT}\s+radius", text)
    if not diam_match and rad_match:
        dims["radius"] = _to_mm(rad_match.group(1), rad_match.group(2))

    # "with radius Xmm" or "with a radius of Xmm"
    rad_match2 = re.search(rf"radius\s+(?:of\s+)?{_NUM_UNIT}", text)
    if not diam_match and not rad_match and rad_match2:
        dims["radius"] = _to_mm(rad_match2.group(1), rad_match2.group(2))

    # Height
    h_match = re.search(rf"{_NUM_UNIT}\s+(?:tall|high|height)", text)
    if h_match:
        dims["height"] = _to_mm(h_match.group(1), h_match.group(2))

    if dims:
        field.describe(ConstraintKind.DIMENSION, **dims)

    return True


def _parse_sphere(text: str, field: MorphicField) -> bool:
    """Match sphere descriptions with radius or diameter."""
    if "sphere" not in text:
        return False

    field.describe(ConstraintKind.CLASS, value="sphere")

    dims: dict[str, float] = {}

    # "Xmm radius" or "radius Xmm" or "with Xmm radius"
    rad_match = re.search(rf"{_NUM_UNIT}\s+radius", text)
    if rad_match:
        dims["radius"] = _to_mm(rad_match.group(1), rad_match.group(2))

    rad_match2 = re.search(rf"radius\s+(?:of\s+)?{_NUM_UNIT}", text)
    if not rad_match and rad_match2:
        dims["radius"] = _to_mm(rad_match2.group(1), rad_match2.group(2))

    # Diameter
    diam_match = re.search(rf"{_NUM_UNIT}\s+diameter", text)
    if not rad_match and not rad_match2 and diam_match:
        diameter = _to_mm(diam_match.group(1), diam_match.group(2))
        dims["radius"] = diameter / 2.0

    if dims:
        field.describe(ConstraintKind.DIMENSION, **dims)

    return True


def _parse_features(text: str, field: MorphicField) -> None:
    """Extract feature descriptions from text.

    Matches patterns like:
        "with a 10mm hole on the top"
        "with a 5mm hole"
    """
    # Hole pattern
    hole_pattern = re.compile(
        rf"(?:with\s+)?(?:a\s+)?{_NUM_UNIT}\s+(?:diameter\s+)?hole"
        rf"(?:\s+on\s+(?:the\s+)?(\w+))?",
        re.IGNORECASE,
    )
    for m in hole_pattern.finditer(text):
        diameter = _to_mm(m.group(1), m.group(2))
        face = m.group(3) or "top"
        field.describe(
            ConstraintKind.FEATURE,
            kind="hole",
            radius=diameter / 2.0,
            face=face,
            axis="y",
        )


def _parse_optimizations(text: str, field: MorphicField) -> None:
    """Extract optimization descriptions from text.

    Matches patterns like:
        "lightweight" → topology optimization, density=0.4
        "topology optimized" → topology optimization, density=0.5
        "grid lattice" → lattice infill, grid pattern
        "bcc lattice with 5mm cells" → lattice infill, BCC, cell_size=5
        "voronoi with 12 cells" → voronoi structure, 12 cells
    """
    # Lightweight → topology at 0.4 density
    if re.search(r"\blightweight\b", text):
        field.describe(ConstraintKind.OPTIMIZATION, kind="topology", density=0.4)
        return

    # Topology optimized
    if re.search(r"\btopology\s+optimized?\b", text):
        field.describe(ConstraintKind.OPTIMIZATION, kind="topology", density=0.5)
        return

    # Lattice patterns
    lattice_match = re.search(r"\b(bcc|grid)?\s*lattice\b", text)
    if lattice_match:
        pattern = lattice_match.group(1) or "grid"
        params: dict[str, Any] = {"kind": "lattice", "pattern": pattern}

        # Cell size: "5mm cells" or "10mm cell"
        cell_match = re.search(rf"{_NUM_UNIT}\s+cells?\b", text)
        if cell_match:
            params["cell_size"] = _to_mm(cell_match.group(1), cell_match.group(2))

        field.describe(ConstraintKind.OPTIMIZATION, **params)
        return

    # Voronoi
    if re.search(r"\bvoronoi\b", text):
        params = {"kind": "voronoi"}

        # Number of cells: "12 cells"
        cells_match = re.search(r"(\d+)\s+cells?\b", text)
        if cells_match:
            params["num_cells"] = int(cells_match.group(1))

        field.describe(ConstraintKind.OPTIMIZATION, **params)
        return
