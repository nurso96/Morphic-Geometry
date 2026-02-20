"""The Morphic Field — the Ω primitive.

A MorphicField is a stateless void that accumulates constraints but holds
no geometry. Geometry only exists at the moment of collapse, computed as
a pure function of the active constraints and a materialization target.

State transitions:
    VOID → (describe) → CONSTRAINED → (collapse) → COLLAPSED
    Any state → (fork) → two independent fields sharing history up to fork
"""

from __future__ import annotations

import copy
from enum import Enum, auto
from typing import Any

from morphic.constraints import ConstraintGraph, ConstraintKind


class FieldState(Enum):
    """The three possible states of a morphic field.

    VOID: No constraints. The field contains all possible geometry.
    CONSTRAINED: Constraints narrow the field. No concrete geometry yet.
    COLLAPSED: A collapse has been computed from the current constraint set.
    """

    VOID = auto()
    CONSTRAINED = auto()
    COLLAPSED = auto()


class MorphicField:
    """The Ω primitive — a stateless void that geometry collapses from.

    A field wraps a ConstraintGraph and provides the high-level API for
    describing geometry through natural language constraints, forking
    into independent sub-fields, and collapsing into concrete representations.

    Collapse is a pure function: same constraints + same target = same output.
    The field never stores geometry — only the constraints that produce it.
    """

    def __init__(self) -> None:
        self._graph = ConstraintGraph()
        self._last_collapse: dict | None = None
        self._last_snapshot: frozenset | None = None
        self._interfaces: dict[str, dict[str, Any]] = {}

    @property
    def graph(self) -> ConstraintGraph:
        """Direct access to the underlying constraint graph."""
        return self._graph

    @property
    def state(self) -> FieldState:
        """Current state of the field based on constraint activity.

        VOID if no active constraints exist.
        COLLAPSED if a collapse has been computed for the current snapshot.
        CONSTRAINED otherwise.
        """
        active = self._graph.active_constraints()
        if not active:
            return FieldState.VOID
        current_snap = self._graph.snapshot()
        if self._last_collapse is not None and self._last_snapshot == current_snap:
            return FieldState.COLLAPSED
        return FieldState.CONSTRAINED

    def describe(self, constraint_kind: ConstraintKind, **params: Any) -> str:
        """Add a constraint to the field, narrowing possible geometry.

        This is the primary API for building geometry from language.
        Each call appends an immutable constraint to the graph.

        Args:
            constraint_kind: What category of constraint (CLASS, DIMENSION, etc.)
            **params: Key-value pairs describing the constraint.

        Returns:
            The constraint's unique id.
        """
        self._invalidate_collapse()
        return self._graph.add(constraint_kind, params)

    def retract(self, constraint_id: str) -> None:
        """Retract a constraint (soft delete).

        The constraint remains in history but is excluded from active
        computations. This may change the field's state.

        Raises:
            KeyError: If constraint_id doesn't exist.
        """
        self._invalidate_collapse()
        self._graph.retract(constraint_id)

    def fork(self, n: int = 2) -> list[MorphicField]:
        """Split this field into n independent copies.

        All copies share identical constraint history up to the fork point,
        then diverge independently. This is how multi-part assemblies are
        created — each part starts from shared design intent.

        Args:
            n: Number of copies to create (default 2).

        Returns:
            List of n independent MorphicField instances.
        """
        return [copy.deepcopy(self) for _ in range(n)]

    def collapse(self, target: dict[str, Any]) -> dict[str, Any]:
        """Force the constrained field into a concrete geometric representation.

        This is a pure function: identical constraints + identical target
        always produce identical output. The result is cached against
        the current constraint snapshot.

        Args:
            target: Materialization target, e.g. {"type": "mesh"}.

        Returns:
            The collapsed geometry (format depends on target type).

        Raises:
            ValueError: If the field is VOID (no constraints to collapse).
            ValueError: If the target type is unknown.
        """
        if self.state == FieldState.VOID:
            raise ValueError("Cannot collapse a VOID field — add constraints first")

        current_snap = self._graph.snapshot()

        # Return cached result if constraints haven't changed
        if self._last_collapse is not None and self._last_snapshot == current_snap:
            return self._last_collapse

        target_type = target.get("type", "")
        if target_type == "mesh":
            from morphic.collapse.solver import solve
            result = solve(self._graph.active_constraints())
        elif target_type == "gcode":
            from morphic.collapse.toolpath import collapse_to_gcode
            profile = target.get("profile")
            layer_height = target.get("layer_height")
            result = collapse_to_gcode(
                self._graph.active_constraints(),
                profile=profile,
                layer_height=layer_height,
            )
        else:
            raise ValueError(f"Unknown collapse target type: {target_type!r}")

        self._last_collapse = result
        self._last_snapshot = current_snap
        return result

    def bind_interface(self, name: str, contract: dict[str, Any]) -> None:
        """Declare an interface contract for connecting forked fields.

        Interfaces define how separate fields relate to each other —
        alignment planes, mating surfaces, clearance zones, etc.
        They are named so that two forked fields can reference the
        same interface by name.

        Args:
            name: Interface identifier (e.g. "top_surface", "bolt_pattern").
            contract: Key-value pairs defining the interface geometry.
        """
        self._interfaces[name] = contract
        self._graph.add(ConstraintKind.INTERFACE, {"name": name, **contract})

    def get_interface(self, name: str) -> dict[str, Any] | None:
        """Retrieve a bound interface contract by name."""
        return self._interfaces.get(name)

    @property
    def interfaces(self) -> dict[str, dict[str, Any]]:
        """All bound interface contracts."""
        return dict(self._interfaces)

    def _invalidate_collapse(self) -> None:
        """Clear cached collapse when constraints change."""
        self._last_collapse = None
        self._last_snapshot = None
