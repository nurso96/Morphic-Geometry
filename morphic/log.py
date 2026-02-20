"""Constraint log — YAML persistence and field diffing.

The log provides save/load for MorphicField state and a diff function
that compares two fields to produce a list of constraint deltas.
Everything is append-only in spirit: loading a field reconstructs
the full constraint history including retractions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from morphic.constraints import ConstraintGraph, ConstraintKind
from morphic.field import MorphicField


@dataclass
class ConstraintDelta:
    """A single difference between two fields.

    Attributes:
        action: 'added', 'removed', or 'retracted'
        constraint_id: The id of the affected constraint.
        kind: The ConstraintKind.
        params: The constraint's params as a dict.
    """

    action: str
    constraint_id: str
    kind: ConstraintKind
    params: dict[str, Any]


def save(field: MorphicField, path: str | Path) -> None:
    """Serialize a MorphicField to a YAML file.

    Persists the full constraint graph including retracted constraints,
    dependency edges, and interface contracts.

    Args:
        field: The field to save.
        path: Filesystem path for the YAML output.
    """
    data = {
        "graph": field.graph.to_dict(),
        "interfaces": field.interfaces,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.dump(data, f, default_flow_style=False, sort_keys=False)


def load(path: str | Path) -> MorphicField:
    """Deserialize a MorphicField from a YAML file.

    Reconstructs the full constraint history and interface contracts.

    Args:
        path: Filesystem path to the YAML file.

    Returns:
        A MorphicField with restored state.

    Raises:
        FileNotFoundError: If path doesn't exist.
    """
    with open(path) as f:
        data = yaml.safe_load(f)

    field = MorphicField()
    field._graph = ConstraintGraph.from_dict(data["graph"])

    for name, contract in data.get("interfaces", {}).items():
        field._interfaces[name] = contract

    return field


def diff(field_a: MorphicField, field_b: MorphicField) -> list[ConstraintDelta]:
    """Compute the difference between two fields.

    Compares active constraint sets by (kind, params) identity.
    Returns a list of deltas describing what changed from A to B.

    Args:
        field_a: The 'before' field.
        field_b: The 'after' field.

    Returns:
        List of ConstraintDelta objects.
    """
    active_a = {c.id: c for c in field_a.graph.active_constraints()}
    active_b = {c.id: c for c in field_b.graph.active_constraints()}

    all_a = {c.id: c for c in field_a.graph._constraints.values()}
    all_b = {c.id: c for c in field_b.graph._constraints.values()}

    deltas = []

    # Constraints in A but not in B's full set → removed
    # Constraints in A active but retracted in B → retracted
    for cid, c in active_a.items():
        if cid not in all_b:
            deltas.append(ConstraintDelta(
                action="removed",
                constraint_id=cid,
                kind=c.kind,
                params=c.params_dict,
            ))
        elif cid in all_b and all_b[cid].retracted:
            deltas.append(ConstraintDelta(
                action="retracted",
                constraint_id=cid,
                kind=c.kind,
                params=c.params_dict,
            ))

    # Constraints in B active but not in A's full set → added
    for cid, c in active_b.items():
        if cid not in all_a:
            deltas.append(ConstraintDelta(
                action="added",
                constraint_id=cid,
                kind=c.kind,
                params=c.params_dict,
            ))

    return deltas
