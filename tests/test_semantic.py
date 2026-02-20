"""Tests for the semantic parser (morphic.semantic).

All tests run entirely offline — no real Anthropic API calls are made.
Network paths are covered by mocking _call_llm at the module boundary.

Proves:
- Regex parser is used first and succeeds without any api_key.
- _build_prompt encodes the required constraint kind names in its system
  message so the LLM knows what schema to emit.
- _parse_llm_response correctly converts bare JSON into a constrained field.
- _parse_llm_response correctly strips markdown code-fence wrappers.
- _parse_llm_response threads FEATURE constraints through to the field.
- semantic_parse uses regex for text it can already parse, even when an
  api_key is supplied (LLM is never called in the happy path).
- Unknown constraint kind strings are silently skipped.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest

from morphic.constraints import ConstraintKind
from morphic.field import FieldState, MorphicField
from morphic.semantic import (
    _build_prompt,
    _parse_llm_response,
    semantic_parse,
)


# ---------------------------------------------------------------------------
# Test 1: regex fallback when no api_key is provided
# ---------------------------------------------------------------------------


class TestRegexFallback:
    """semantic_parse uses the regex parser when possible, regardless of keys."""

    def test_falls_back_to_regex_no_api_key(self):
        """A simple cube description succeeds via regex without any api_key."""
        field = semantic_parse("a 50mm cube")

        assert isinstance(field, MorphicField)
        assert field.state == FieldState.CONSTRAINED

        class_constraints = field.graph.constraints_by_kind(ConstraintKind.CLASS)
        assert len(class_constraints) == 1
        assert class_constraints[0].params_dict["value"] == "box"

        dim_constraints = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        assert len(dim_constraints) == 1
        dims = dim_constraints[0].params_dict
        assert dims["width"] == 50.0
        assert dims["height"] == 50.0
        assert dims["depth"] == 50.0


# ---------------------------------------------------------------------------
# Test 2: _build_prompt encodes constraint kinds in the system message
# ---------------------------------------------------------------------------


class TestBuildPrompt:
    """_build_prompt returns messages containing the expected schema keywords."""

    def test_prompt_contains_constraint_kinds(self):
        """The generated prompt system message names CLASS, DIMENSION, FEATURE."""
        messages = _build_prompt("a 50mm box")

        # Must return a two-element list
        assert len(messages) == 2

        system_content: str = messages[0]["content"]
        user_content: str = messages[1]["content"]

        # Core constraint kinds must appear in the system instruction
        assert "CLASS" in system_content
        assert "DIMENSION" in system_content
        assert "FEATURE" in system_content

        # The user message must include the original text
        assert "a 50mm box" in user_content

    def test_prompt_roles(self):
        """Messages carry correct role labels."""
        messages = _build_prompt("a sphere")
        assert messages[0]["role"] == "system"
        assert messages[1]["role"] == "user"

    def test_prompt_includes_unit_conversion_rule(self):
        """System prompt reminds the model to convert inches to mm."""
        messages = _build_prompt("a 2 inch cube")
        assert "25.4" in messages[0]["content"]


# ---------------------------------------------------------------------------
# Test 3: _parse_llm_response with valid bare JSON
# ---------------------------------------------------------------------------


class TestParseLLMResponseValidJSON:
    """_parse_llm_response converts raw JSON into a constrained MorphicField."""

    def test_parse_llm_response_valid_json(self):
        """CLASS + DIMENSION JSON produces a CONSTRAINED field."""
        mock_response = (
            '{"constraints": ['
            '{"kind": "CLASS", "params": {"value": "box"}}, '
            '{"kind": "DIMENSION", "params": {"width": 50, "height": 50, "depth": 50}}'
            "]}"
        )

        field = _parse_llm_response(mock_response)

        assert isinstance(field, MorphicField)
        assert field.state == FieldState.CONSTRAINED

        class_cs = field.graph.constraints_by_kind(ConstraintKind.CLASS)
        assert len(class_cs) == 1
        assert class_cs[0].params_dict["value"] == "box"

        dim_cs = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        assert len(dim_cs) == 1
        dims = dim_cs[0].params_dict
        assert dims["width"] == 50
        assert dims["height"] == 50
        assert dims["depth"] == 50

    def test_parse_llm_response_preserves_constraint_order(self):
        """Constraints are added in JSON array order."""
        mock_response = (
            '{"constraints": ['
            '{"kind": "CLASS", "params": {"value": "cylinder"}}, '
            '{"kind": "DIMENSION", "params": {"radius": 15, "height": 100}}'
            "]}"
        )

        field = _parse_llm_response(mock_response)
        active = field.graph.active_constraints()

        # First active constraint must be CLASS
        assert active[0].kind == ConstraintKind.CLASS
        assert active[1].kind == ConstraintKind.DIMENSION


# ---------------------------------------------------------------------------
# Test 4: _parse_llm_response strips markdown code fences
# ---------------------------------------------------------------------------


class TestParseLLMResponseCodeBlock:
    """_parse_llm_response handles ```json ... ``` wrapped responses."""

    def test_parse_llm_response_with_code_block(self):
        """JSON wrapped in ```json ... ``` is parsed correctly."""
        mock_response = (
            "```json\n"
            '{"constraints": ['
            '{"kind": "CLASS", "params": {"value": "sphere"}}, '
            '{"kind": "DIMENSION", "params": {"radius": 25}}'
            "]}\n"
            "```"
        )

        field = _parse_llm_response(mock_response)

        class_cs = field.graph.constraints_by_kind(ConstraintKind.CLASS)
        assert class_cs[0].params_dict["value"] == "sphere"

        dim_cs = field.graph.constraints_by_kind(ConstraintKind.DIMENSION)
        assert dim_cs[0].params_dict["radius"] == 25

    def test_parse_llm_response_plain_fence(self):
        """JSON wrapped in plain ``` ... ``` (no language tag) is parsed."""
        mock_response = (
            "```\n"
            '{"constraints": [{"kind": "CLASS", "params": {"value": "box"}}]}\n'
            "```"
        )

        field = _parse_llm_response(mock_response)
        class_cs = field.graph.constraints_by_kind(ConstraintKind.CLASS)
        assert len(class_cs) == 1

    def test_parse_llm_response_prose_around_json(self):
        """JSON embedded in surrounding prose is extracted via brace search."""
        mock_response = (
            'Here are the constraints:\n'
            '{"constraints": [{"kind": "CLASS", "params": {"value": "box"}}]}\n'
            "I hope that helps!"
        )

        field = _parse_llm_response(mock_response)
        class_cs = field.graph.constraints_by_kind(ConstraintKind.CLASS)
        assert len(class_cs) == 1


# ---------------------------------------------------------------------------
# Test 5: _parse_llm_response with FEATURE constraint
# ---------------------------------------------------------------------------


class TestParseLLMResponseWithFeature:
    """FEATURE constraints in the JSON payload produce the correct field state."""

    def test_parse_llm_response_with_feature(self):
        """A FEATURE constraint is correctly threaded into the MorphicField."""
        mock_response = (
            '{"constraints": ['
            '{"kind": "CLASS", "params": {"value": "box"}}, '
            '{"kind": "DIMENSION", "params": {"width": 60, "height": 40, "depth": 30}}, '
            '{"kind": "FEATURE", "params": {"kind": "hole", "radius": 5, "axis": "z"}}'
            "]}"
        )

        field = _parse_llm_response(mock_response)

        feature_cs = field.graph.constraints_by_kind(ConstraintKind.FEATURE)
        assert len(feature_cs) == 1
        params = feature_cs[0].params_dict
        assert params["kind"] == "hole"
        assert params["radius"] == 5
        assert params["axis"] == "z"

    def test_parse_llm_response_multiple_features(self):
        """Multiple FEATURE entries each become a separate constraint."""
        mock_response = (
            '{"constraints": ['
            '{"kind": "CLASS", "params": {"value": "box"}}, '
            '{"kind": "FEATURE", "params": {"kind": "hole", "radius": 3}}, '
            '{"kind": "FEATURE", "params": {"kind": "slot", "width": 5}}'
            "]}"
        )

        field = _parse_llm_response(mock_response)
        feature_cs = field.graph.constraints_by_kind(ConstraintKind.FEATURE)
        assert len(feature_cs) == 2


# ---------------------------------------------------------------------------
# Test 6: regex success prevents LLM call even with an api_key
# ---------------------------------------------------------------------------


class TestRegexSuccessSkipsLLM:
    """When regex succeeds, _call_llm must never be invoked."""

    def test_regex_success_skips_llm(self):
        """semantic_parse on a known pattern never touches the LLM."""
        with patch("morphic.semantic._call_llm") as mock_llm:
            field = semantic_parse("a 50mm cube", api_key="fake-key-12345")

        # The LLM must not have been called at all
        mock_llm.assert_not_called()

        # The returned field must still be valid
        assert field.state == FieldState.CONSTRAINED
        class_cs = field.graph.constraints_by_kind(ConstraintKind.CLASS)
        assert class_cs[0].params_dict["value"] == "box"

    def test_cylinder_regex_success_skips_llm(self):
        """Cylinder descriptions are also handled by regex, not LLM."""
        with patch("morphic.semantic._call_llm") as mock_llm:
            field = semantic_parse(
                "a cylinder 30mm diameter 100mm tall", api_key="sk-fake"
            )

        mock_llm.assert_not_called()
        class_cs = field.graph.constraints_by_kind(ConstraintKind.CLASS)
        assert class_cs[0].params_dict["value"] == "cylinder"


# ---------------------------------------------------------------------------
# Test 7: unknown constraint kinds are silently skipped
# ---------------------------------------------------------------------------


class TestUnknownKindSkipped:
    """Unrecognised kind strings in the JSON payload are silently ignored."""

    def test_parse_llm_response_unknown_kind_skipped(self):
        """An unknown kind ('TOPOGRAPHY') does not raise — it is dropped."""
        mock_response = (
            '{"constraints": ['
            '{"kind": "CLASS", "params": {"value": "box"}}, '
            '{"kind": "TOPOGRAPHY", "params": {"some": "value"}}, '
            '{"kind": "DIMENSION", "params": {"width": 10, "height": 10, "depth": 10}}'
            "]}"
        )

        # Must not raise despite the unknown kind
        field = _parse_llm_response(mock_response)

        active = field.graph.active_constraints()
        kinds = [c.kind for c in active]

        # CLASS and DIMENSION must be present
        assert ConstraintKind.CLASS in kinds
        assert ConstraintKind.DIMENSION in kinds

        # Total constraint count must be 2 (TOPOGRAPHY was dropped)
        assert len(active) == 2

    def test_all_unknown_kinds_produce_void_field(self):
        """A payload with only unknown kinds produces a VOID field."""
        mock_response = (
            '{"constraints": ['
            '{"kind": "UNKNOWN_A", "params": {}}, '
            '{"kind": "UNKNOWN_B", "params": {}}'
            "]}"
        )

        field = _parse_llm_response(mock_response)
        assert field.state == FieldState.VOID


# ---------------------------------------------------------------------------
# Test 8: LLM fallback path via mock (no real network call)
# ---------------------------------------------------------------------------


class TestLLMFallbackPath:
    """When regex fails and an api_key is provided, _call_llm is invoked."""

    def test_llm_called_when_regex_fails(self):
        """Unrecognisable text triggers _call_llm when api_key is present."""
        llm_json = (
            '{"constraints": ['
            '{"kind": "CLASS", "params": {"value": "box"}}, '
            '{"kind": "DIMENSION", "params": {"width": 80, "height": 40, "depth": 20}}'
            "]}"
        )

        with patch("morphic.semantic._call_llm", return_value=llm_json) as mock_llm:
            field = semantic_parse(
                "make me a rectangular tray for my desk", api_key="sk-test"
            )

        mock_llm.assert_called_once_with(
            "make me a rectangular tray for my desk", "sk-test"
        )

        class_cs = field.graph.constraints_by_kind(ConstraintKind.CLASS)
        assert class_cs[0].params_dict["value"] == "box"

    def test_no_api_key_regex_failure_raises(self):
        """Unrecognisable text with no api_key raises ValueError."""
        with pytest.raises(ValueError, match="Could not parse"):
            semantic_parse("paint the wall blue")

    def test_llm_not_called_when_no_api_key(self):
        """_call_llm is never invoked when api_key is None."""
        with patch("morphic.semantic._call_llm") as mock_llm:
            with pytest.raises(ValueError):
                semantic_parse("nonsense text with no geometry")

        mock_llm.assert_not_called()
