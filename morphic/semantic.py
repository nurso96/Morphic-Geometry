"""LLM-powered semantic parser with regex fallback.

Extends the deterministic regex parser with an optional Anthropic API path.
The contract is simple:

    1. Try the regex parser — fast, offline, zero cost.
    2. If regex raises ValueError (no CLASS constraint found) AND an api_key is
       provided, delegate to Claude to extract structured constraints from the
       natural language text.
    3. If no api_key is available, propagate the original error (or return the
       partial regex result if it succeeded).

The LLM path is a pure I/O operation: it sends text and receives JSON.
All JSON-to-field mapping happens locally with no further API calls.

Dependency on the ``anthropic`` package is optional:

    pip install 'morphic-geometry[semantic]'

If the package is absent and an api_key is supplied, an ImportError is raised
rather than silently falling through to a wrong result.
"""

from __future__ import annotations

import json
import re
from typing import Any

from morphic.constraints import ConstraintKind
from morphic.field import MorphicField

# ---------------------------------------------------------------------------
# Optional dependency: anthropic SDK
# ---------------------------------------------------------------------------

try:
    import anthropic  # type: ignore[import-untyped]

    _HAS_ANTHROPIC = True
except ImportError:
    _HAS_ANTHROPIC = False


# ---------------------------------------------------------------------------
# Prompt construction
# ---------------------------------------------------------------------------

_SYSTEM_PROMPT = """\
You are a geometric constraint extractor. Given a natural language description
of a 3D object, extract structured constraints in this JSON format:
{
  "constraints": [
    {"kind": "CLASS", "params": {"value": "box"}},
    {"kind": "DIMENSION", "params": {"width": 50, "height": 30, "depth": 20}},
    {"kind": "FEATURE", "params": {"kind": "hole", "radius": 5, "axis": "z"}}
  ]
}
Rules:
- All dimensions in mm (convert if needed: 1 inch = 25.4mm)
- CLASS must be one of: box, cylinder, sphere, extrude
- FEATURE kinds: hole, slot, boss
- OPTIMIZATION kinds: topology, lattice, voronoi
- If dimensions are ambiguous, use reasonable defaults
- Extract ALL geometric information from the text\
"""

# Map from JSON kind strings to ConstraintKind enum members.
# Unknown strings are silently skipped in _parse_llm_response.
_KIND_MAP: dict[str, ConstraintKind] = {
    "CLASS": ConstraintKind.CLASS,
    "DIMENSION": ConstraintKind.DIMENSION,
    "FEATURE": ConstraintKind.FEATURE,
    "MODIFIER": ConstraintKind.MODIFIER,
    "RELATION": ConstraintKind.RELATION,
    "INTERFACE": ConstraintKind.INTERFACE,
    "MANUFACTURING": ConstraintKind.MANUFACTURING,
    "OPTIMIZATION": ConstraintKind.OPTIMIZATION,
}


def _build_prompt(text: str) -> list[dict[str, str]]:
    """Construct the message list for the Anthropic API call.

    Returns a two-element list:
        [0] — system role message containing the extraction instructions.
        [1] — user role message containing the raw natural language input.

    The system message contains the full JSON schema and extraction rules so
    the model knows exactly what constraint kinds and param shapes to emit.

    Args:
        text: The natural language geometry description to be parsed.

    Returns:
        A list of role/content dicts compatible with the Anthropic messages API.
    """
    return [
        {"role": "system", "content": _SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Extract geometric constraints from the following description "
                f"and return ONLY valid JSON matching the schema above:\n\n{text}"
            ),
        },
    ]


# ---------------------------------------------------------------------------
# LLM API call
# ---------------------------------------------------------------------------


def _call_llm(text: str, api_key: str) -> str:
    """Send the geometry description to Claude and return the raw response text.

    This is the only function that performs actual network I/O. It is kept as a
    standalone function so that tests can mock it at the module boundary without
    needing a live API key.

    Args:
        text: Natural language geometry description.
        api_key: Anthropic API key.

    Returns:
        Raw response string from the model (may contain markdown fences).

    Raises:
        ImportError: If the ``anthropic`` package is not installed.
    """
    if not _HAS_ANTHROPIC:
        raise ImportError(
            "Install anthropic: pip install 'morphic-geometry[semantic]'"
        )

    client = anthropic.Anthropic(api_key=api_key)
    messages = _build_prompt(text)
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        system=messages[0]["content"],
        messages=[{"role": "user", "content": messages[1]["content"]}],
    )
    return response.content[0].text


# ---------------------------------------------------------------------------
# LLM response parsing
# ---------------------------------------------------------------------------


def _extract_json(text: str) -> str:
    """Extract a JSON object string from plain text or markdown code blocks.

    Handles three common LLM output styles:
        1. Markdown-fenced with language tag:  ```json\\n{...}\\n```
        2. Markdown-fenced without tag:        ```\\n{...}\\n```
        3. Bare JSON object inline in text:    {  ...  }

    The fence patterns are tried first; if no fence is found the function
    locates the outermost ``{`` / ``}`` pair in the raw text.

    Args:
        text: Raw LLM response text.

    Returns:
        A string containing only the JSON object, without surrounding prose
        or code-fence markers.

    Raises:
        ValueError: If no JSON object boundary can be located in the text.
    """
    # Match ```json ... ``` or ``` ... ``` (case-insensitive, dotall)
    fence_match = re.search(
        r"```(?:json)?\s*\n?(.*?)\n?```",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    if fence_match:
        return fence_match.group(1).strip()

    # Bare JSON: locate first '{' and last '}'
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in LLM response: {text!r}")
    return text[start : end + 1]


def _parse_llm_response(response_text: str) -> MorphicField:
    """Convert a Claude JSON response into a constrained MorphicField.

    The response may be bare JSON or wrapped in a markdown code fence
    (```json ... ``` or ``` ... ```).  Either form is handled via
    ``_extract_json``.

    Unknown ``kind`` values in the constraint list are silently skipped so
    that the parser is forward-compatible with future constraint categories
    and robust against minor model hallucinations.

    Each accepted constraint entry calls ``field.describe()`` with the
    matching ConstraintKind and the ``params`` dict unpacked as keyword
    arguments, producing a field that is identical in structure to one
    created by the regex parser.

    Args:
        response_text: Raw text returned by the LLM.

    Returns:
        A MorphicField with all recognised constraints applied.

    Raises:
        ValueError: If the response contains no valid JSON object.
        json.JSONDecodeError: If the extracted text is not valid JSON.
    """
    json_str = _extract_json(response_text)
    data: dict[str, Any] = json.loads(json_str)
    field = MorphicField()

    for entry in data.get("constraints", []):
        kind_str: str = entry.get("kind", "")
        params: dict[str, Any] = entry.get("params", {})

        # Normalise to uppercase for case-insensitive matching
        constraint_kind = _KIND_MAP.get(kind_str.upper())
        if constraint_kind is None:
            # Unknown kind — skip silently for forward-compatibility.
            continue

        field.describe(constraint_kind, **params)

    return field


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def semantic_parse(text: str, api_key: str | None = None) -> MorphicField:
    """Parse a geometry description using regex, with LLM fallback.

    The morphic field returned is always produced from the same stateless
    constraint pipeline — the regex path and the LLM path both ultimately
    call ``field.describe()`` with the same ConstraintKind values.

    Resolution order:
        1. Attempt the regex parser (fast, offline, deterministic).
        2. If regex raises ``ValueError`` (no recognisable CLASS found) and an
           ``api_key`` is provided, delegate to the Anthropic API.
        3. If no ``api_key`` is provided, re-raise the original error.

    Args:
        text: Natural language description of the desired geometry.
        api_key: Optional Anthropic API key. When ``None`` the function
            operates entirely offline.

    Returns:
        A MorphicField in CONSTRAINED state with extracted geometry constraints.

    Raises:
        ValueError: If the text cannot be parsed and no api_key is available.
        ImportError: If an api_key is provided but ``anthropic`` is not
            installed.
    """
    from morphic.parser import parse as regex_parse  # local import avoids cycle

    try:
        # Fast path: regex parser handles the vast majority of inputs.
        return regex_parse(text)
    except ValueError as regex_error:
        if api_key is None:
            # No fallback available — surface the original error.
            raise

        # Slow path: regex could not find a CLASS constraint. Ask the LLM.
        raw_response = _call_llm(text, api_key)
        try:
            return _parse_llm_response(raw_response)
        except (json.JSONDecodeError, KeyError) as parse_error:
            # LLM returned malformed JSON — raise with context.
            raise ValueError(
                f"LLM response could not be parsed as constraint JSON: "
                f"{parse_error}"
            ) from regex_error
