"""Tests for the Morphic Geometry CLI (morphic/cli.py).

Validates the full end-to-end pipeline from command-line arguments through
parsing, collapse, and file export. Each test exercises the public contract
of main() — a function that accepts a list of argument strings and returns
an integer exit code.

The CLI is stateless: identical arguments must produce identical output files.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from morphic.cli import main


# ---------------------------------------------------------------------------
# 1. Basic STL output
# ---------------------------------------------------------------------------


def test_simple_description_produces_stl(tmp_path: Path) -> None:
    """A valid description with an explicit output path returns 0 and writes the file.

    Exercises the full parse → collapse → STL export path for the most
    common user invocation pattern.
    """
    out = tmp_path / "cube.stl"
    result = main(["a 50mm cube", "-o", str(out)])

    assert result == 0
    assert out.exists(), "STL file was not created"
    assert out.stat().st_size > 0, "STL file is empty"


# ---------------------------------------------------------------------------
# 2. YAML format
# ---------------------------------------------------------------------------


def test_yaml_format(tmp_path: Path) -> None:
    """--format yaml writes a YAML constraint dump containing 'CLASS'.

    The YAML output encodes the constraint graph, not geometry, so the
    word 'CLASS' must appear as the kind of the shape's primary constraint.
    """
    out = tmp_path / "cube.yaml"
    result = main(["a 50mm cube", "--format", "yaml", "-o", str(out)])

    assert result == 0
    assert out.exists(), "YAML file was not created"
    content = out.read_text()
    assert "CLASS" in content, f"Expected 'CLASS' in YAML output, got:\n{content}"


# ---------------------------------------------------------------------------
# 3. Custom output path
# ---------------------------------------------------------------------------


def test_output_controls_path(tmp_path: Path) -> None:
    """The -o / --output argument determines exactly where the file lands.

    Verifies that the file appears at the path supplied by the caller, not
    at any default location derived from the description slug.
    """
    out = tmp_path / "custom.stl"
    result = main(["a 50mm cube", "-o", str(out)])

    assert result == 0
    assert out.exists(), "File not created at the explicitly requested path"


# ---------------------------------------------------------------------------
# 4. Printer validation with oversized geometry
# ---------------------------------------------------------------------------


def test_printer_validation_oversized(tmp_path: Path) -> None:
    """An oversized part still produces a file — validation warns, never aborts.

    A 500 mm cube exceeds the fdm_generic build volume on every axis, so
    manufacturing warnings are emitted, but the STL is still written and the
    exit code is 0. Validation informs; it never silently discards geometry.
    """
    out = tmp_path / "big.stl"
    result = main(["a 500mm cube", "--printer", "fdm_generic", "-o", str(out)])

    assert result == 0
    assert out.exists(), "STL file was not created despite validation warnings"


# ---------------------------------------------------------------------------
# 5. Quiet mode suppresses stdout
# ---------------------------------------------------------------------------


def test_quiet_suppresses_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """The -q / --quiet flag silences all informational output.

    Errors are still permitted on stderr (they bypass the quiet guard), but
    the normal progress lines — version banner, constraint list, mesh stats,
    saved-path — must not appear on stdout.
    """
    out = tmp_path / "q.stl"
    result = main(["a 50mm cube", "-q", "-o", str(out)])

    assert result == 0
    captured = capsys.readouterr()
    assert captured.out == "", (
        f"Expected empty stdout with --quiet, got:\n{captured.out!r}"
    )


# ---------------------------------------------------------------------------
# 6. Unparseable description returns exit code 1
# ---------------------------------------------------------------------------


def test_invalid_description_returns_error(tmp_path: Path) -> None:
    """A description with no recognisable geometry causes main() to return 1.

    The parser raises ValueError when it cannot extract a shape class.
    The CLI must catch this and return exit code 1 instead of crashing.
    The output file must NOT be created in this case.
    """
    out = tmp_path / "err.stl"
    result = main(["paint it blue", "-o", str(out)])

    assert result == 1
    assert not out.exists(), "Output file should not be created when parsing fails"


# ---------------------------------------------------------------------------
# 7. Default output directory
# ---------------------------------------------------------------------------


def test_default_output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Without -o, the CLI creates morphic_output/ in the current directory.

    monkeypatch.chdir() ensures the default directory is created inside
    tmp_path so the test is hermetic and leaves no artifacts in the repo.
    """
    monkeypatch.chdir(tmp_path)
    result = main(["a 50mm cube"])

    assert result == 0
    assert (tmp_path / "morphic_output").exists(), (
        "Expected morphic_output/ directory to be created in cwd"
    )
    # At least one file should exist inside the output directory
    output_files = list((tmp_path / "morphic_output").iterdir())
    assert len(output_files) > 0, "morphic_output/ was created but contains no files"
