"""Constraint system for the Morphic Geometry engine.

A Constraint is an immutable record describing one aspect of desired geometry.
A ConstraintGraph is a DAG of constraints that collectively define a shape.
Constraints are never deleted — only retracted (soft delete). This preserves
full history and makes the system auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any
from uuid import uuid4


class ConstraintKind(Enum):
    """Categories of geometric constraint.

    Each kind narrows the morphic field differently:
    - CLASS: what the shape fundamentally is (box, cylinder, etc.)
    - DIMENSION: measurable extents (width, height, radius)
    - FEATURE: sub-geometry (fillet, chamfer, hole)
    - MODIFIER: transformations (shell, pattern, mirror)
    - RELATION: links between fields (aligned_to, covers_top)
    - INTERFACE: connection contracts between forked fields
    - MANUFACTURING: fabrication requirements (tolerance, material)
    - OPTIMIZATION: performance hints (mesh resolution, simplification)
    """

    CLASS = auto()
    DIMENSION = auto()
    FEATURE = auto()
    MODIFIER = auto()
    RELATION = auto()
    INTERFACE = auto()
    MANUFACTURING = auto()
    OPTIMIZATION = auto()


_DICT_MARKER = "__dict__"


def _freeze(obj: Any) -> Any:
    """Recursively freeze a value for immutable storage.

    Dicts are tagged with a sentinel marker to distinguish them from
    frozen lists/tuples during thaw. This prevents ambiguity when
    params contain lists of pairs (e.g. profile coordinates).
    """
    if isinstance(obj, dict):
        return (_DICT_MARKER, tuple(sorted((k, _freeze(v)) for k, v in obj.items())))
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    return obj


def _thaw(obj: Any) -> Any:
    """Reverse of _freeze — convert frozen tuples back to dicts/lists.

    Tagged tuples (starting with _DICT_MARKER) become dicts.
    Untagged tuples become lists (preserving nested structure).
    """
    if isinstance(obj, tuple):
        if len(obj) >= 1 and obj[0] == _DICT_MARKER:
            return {k: _thaw(v) for k, v in obj[1]}
        return [_thaw(v) for v in obj]
    return obj


@dataclass(frozen=True)
class Constraint:
    """An immutable geometric constraint.

    Once created, a Constraint never changes. Retraction is handled by
    creating a new Constraint with retracted=True (actually, the graph
    tracks retraction so the constraint object itself stays frozen).

    Attributes:
        id: Unique identifier (uuid4 hex string).
        timestamp: Monotonic ordering counter — NOT wall-clock time.
        kind: What category of constraint this is.
        params: Frozen key-value pairs describing the constraint.
        retracted: Soft-delete flag. True means this constraint is logically removed.
    """

    id: str
    timestamp: int
    kind: ConstraintKind
    params: tuple  # frozen representation of dict
    retracted: bool = False

    @property
    def params_dict(self) -> dict[str, Any]:
        """Return params as a regular dict."""
        if not self.params:
            return {}
        result = _thaw(self.params)
        return result if isinstance(result, dict) else {}

    def __repr__(self) -> str:
        return (
            f"Constraint(id={self.id[:8]}..., ts={self.timestamp}, "
            f"kind={self.kind.name}, params={self.params_dict}, "
            f"retracted={self.retracted})"
        )


class ConstraintGraph:
    """A directed acyclic graph of geometric constraints.

    The graph is append-only: constraints are added but never removed.
    Retraction marks a constraint as inactive without deleting it.
    Dependencies form a DAG that determines resolution order.

    This IS the 'CAD file' in the morphic paradigm.
    """

    def __init__(self) -> None:
        self._constraints: dict[str, Constraint] = {}
        self._edges: dict[str, set[str]] = {}  # child -> set of parent ids
        self._counter: int = 0

    def add(self, kind: ConstraintKind, params: dict[str, Any] | None = None) -> str:
        """Append a constraint to the graph.

        Args:
            kind: The constraint category.
            params: Key-value pairs describing the constraint.

        Returns:
            The constraint's unique id.
        """
        cid = uuid4().hex
        frozen_params = _freeze(params or {})
        c = Constraint(
            id=cid,
            timestamp=self._counter,
            kind=kind,
            params=frozen_params,
        )
        self._counter += 1
        self._constraints[cid] = c
        self._edges[cid] = set()
        return cid

    def retract(self, constraint_id: str) -> None:
        """Soft-delete a constraint by marking it retracted.

        The constraint remains in the graph for history/audit purposes.
        It will be excluded from active_constraints() and resolve_order().

        Raises:
            KeyError: If constraint_id doesn't exist.
        """
        old = self._constraints[constraint_id]
        # Create a new frozen instance with retracted=True
        self._constraints[constraint_id] = Constraint(
            id=old.id,
            timestamp=old.timestamp,
            kind=old.kind,
            params=old.params,
            retracted=True,
        )

    def active_constraints(self) -> list[Constraint]:
        """Return all non-retracted constraints in timestamp order."""
        return sorted(
            (c for c in self._constraints.values() if not c.retracted),
            key=lambda c: c.timestamp,
        )

    def constraints_by_kind(self, kind: ConstraintKind) -> list[Constraint]:
        """Return active constraints of a given kind, in timestamp order."""
        return [c for c in self.active_constraints() if c.kind == kind]

    def depends_on(self, child_id: str, parent_id: str) -> None:
        """Declare that child_id depends on parent_id.

        This means parent must be resolved before child during collapse.

        Raises:
            KeyError: If either id doesn't exist.
            ValueError: If adding this edge would create a cycle.
        """
        if child_id not in self._constraints:
            raise KeyError(f"Unknown child constraint: {child_id}")
        if parent_id not in self._constraints:
            raise KeyError(f"Unknown parent constraint: {parent_id}")

        # Check for cycle before adding
        self._edges[child_id].add(parent_id)
        if self._has_cycle():
            self._edges[child_id].discard(parent_id)
            raise ValueError(
                f"Adding edge {child_id[:8]}→{parent_id[:8]} would create a cycle"
            )

    def _has_cycle(self) -> bool:
        """Detect cycles using DFS with coloring."""
        WHITE, GRAY, BLACK = 0, 1, 2
        color = {cid: WHITE for cid in self._constraints}

        def visit(node: str) -> bool:
            color[node] = GRAY
            for parent in self._edges.get(node, set()):
                if color[parent] == GRAY:
                    return True
                if color[parent] == WHITE and visit(parent):
                    return True
            color[node] = BLACK
            return False

        return any(
            visit(cid) for cid, c in color.items() if c == WHITE
        )

    def resolve_order(self) -> list[Constraint]:
        """Topological sort of active constraints respecting dependencies.

        Returns constraints in the order they should be resolved during
        collapse: parents before children.
        """
        active_ids = {c.id for c in self.active_constraints()}

        # Kahn's algorithm
        in_degree: dict[str, int] = {cid: 0 for cid in active_ids}
        adj: dict[str, list[str]] = {cid: [] for cid in active_ids}

        for child_id in active_ids:
            for parent_id in self._edges.get(child_id, set()):
                if parent_id in active_ids:
                    adj[parent_id].append(child_id)
                    in_degree[child_id] += 1

        # Start with nodes that have no dependencies
        queue = sorted(
            [cid for cid, deg in in_degree.items() if deg == 0],
            key=lambda cid: self._constraints[cid].timestamp,
        )
        result = []

        while queue:
            node = queue.pop(0)
            result.append(self._constraints[node])
            for child in sorted(adj[node], key=lambda c: self._constraints[c].timestamp):
                in_degree[child] -= 1
                if in_degree[child] == 0:
                    queue.append(child)
            queue.sort(key=lambda cid: self._constraints[cid].timestamp)

        return result

    def snapshot(self) -> frozenset:
        """Return a hashable, deterministic snapshot of active constraints.

        Two graphs with the same active constraints produce the same snapshot.
        This is used as a cache key for collapse memoization.
        """
        active = self.active_constraints()
        return frozenset(
            (c.kind, c.params) for c in active
        )

    def to_dict(self) -> dict:
        """Serialize the graph to a plain dict (YAML-safe).

        Preserves full history including retracted constraints.
        """
        constraints = []
        for c in sorted(self._constraints.values(), key=lambda x: x.timestamp):
            constraints.append({
                "id": c.id,
                "timestamp": c.timestamp,
                "kind": c.kind.name,
                "params": c.params_dict,
                "retracted": c.retracted,
            })

        edges = {
            child: sorted(parents)
            for child, parents in self._edges.items()
            if parents
        }

        return {
            "constraints": constraints,
            "edges": edges,
            "counter": self._counter,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ConstraintGraph:
        """Deserialize a graph from a plain dict.

        Restores full constraint history, edges, and counter state.
        """
        graph = cls()

        max_ts = -1
        for cd in data["constraints"]:
            c = Constraint(
                id=cd["id"],
                timestamp=cd["timestamp"],
                kind=ConstraintKind[cd["kind"]],
                params=_freeze(cd["params"]),
                retracted=cd.get("retracted", False),
            )
            graph._constraints[c.id] = c
            if c.id not in graph._edges:
                graph._edges[c.id] = set()
            max_ts = max(max_ts, c.timestamp)

        for child, parents in data.get("edges", {}).items():
            graph._edges.setdefault(child, set()).update(parents)

        graph._counter = max_ts + 1
        return graph
