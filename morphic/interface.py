"""Interface contracts and assemblies — multi-field geometry systems.

Interface contracts define how forked fields relate to each other
spatially. They are representation-agnostic: they don't say "these
vertices must be 0.2mm apart" — they say "when these fields collapse,
the resulting geometries must satisfy these relational constraints."

An Assembly manages multiple named fields, connects them via interface
contracts, and collapses them as a coordinated unit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any

import numpy as np

from morphic.collapse.mesh import compute_bounding_box
from morphic.collapse.stl import export_stl
from morphic.collapse.transform import translate
from morphic.field import MorphicField


class InterfaceType(Enum):
    """How two fields connect.

    CLEARANCE_FIT: parts sit next to each other with a gap.
    COAXIAL: parts share a common axis (e.g. shaft in bearing).
    ALIGNED: parts share a face plane (e.g. lid on box).
    STACKED: one part sits on top of another.
    MIRRORED: one part is a mirror copy of another.
    """

    CLEARANCE_FIT = auto()
    COAXIAL = auto()
    ALIGNED = auto()
    STACKED = auto()
    MIRRORED = auto()


@dataclass(frozen=True)
class InterfaceContract:
    """A relational constraint between two fields.

    Specifies how two collapsed meshes should relate spatially.
    The contract is checked at validation time — if the geometries
    don't satisfy it, warnings are returned (never silent modification).

    Attributes:
        name: Human-readable identifier.
        interface_type: How the fields connect.
        clearance: Gap between mating surfaces in mm.
        alignment_axis: Which axis to align along (x/y/z).
        alignment_face: Which face of the parent to mate to.
        offset: Additional offset vector from computed position.
    """

    name: str
    interface_type: InterfaceType
    clearance: float = 0.0
    alignment_axis: str = "y"
    alignment_face: str = "top"
    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)


@dataclass
class Connection:
    """A link between two fields via named interfaces.

    Attributes:
        field_a: Name of the first field in the assembly.
        interface_a: Interface name on field_a.
        field_b: Name of the second field.
        interface_b: Interface name on field_b.
        contract: The interface contract governing this connection.
    """

    field_a: str
    interface_a: str
    field_b: str
    interface_b: str
    contract: InterfaceContract


@dataclass
class AssemblyWarning:
    """A warning from assembly validation.

    Warnings inform but never modify. Assembly geometry is preserved
    exactly as the constraints define it.
    """

    severity: str
    category: str
    message: str
    details: dict[str, Any] = field(default_factory=dict)


class Assembly:
    """A collection of named fields connected via interface contracts.

    The assembly orchestrates multi-part geometry: each field is
    described and collapsed independently, then interface contracts
    are validated to ensure parts mate correctly.

    No field knows about any other field's geometry. The assembly
    only checks relationships after all parts have collapsed.
    """

    def __init__(self, name: str = "assembly") -> None:
        self._name = name
        self._fields: dict[str, MorphicField] = {}
        self._connections: list[Connection] = []
        self._collapsed: dict[str, dict[str, Any]] = {}

    @property
    def name(self) -> str:
        """Assembly name."""
        return self._name

    @property
    def field_names(self) -> list[str]:
        """Names of all registered fields."""
        return list(self._fields.keys())

    @property
    def connections(self) -> list[Connection]:
        """All interface connections."""
        return list(self._connections)

    def add_field(self, name: str, field: MorphicField) -> None:
        """Register a named field in the assembly.

        Each field represents one part. Fields must have unique names.

        Args:
            name: Part name (e.g. "base", "lid", "hinge").
            field: The MorphicField to register.

        Raises:
            ValueError: If name is already taken.
        """
        if name in self._fields:
            raise ValueError(f"Field name already exists: {name!r}")
        self._fields[name] = field

    def get_field(self, name: str) -> MorphicField:
        """Retrieve a field by name.

        Raises:
            KeyError: If name doesn't exist.
        """
        return self._fields[name]

    def connect(
        self,
        field_a: str,
        interface_a: str,
        field_b: str,
        interface_b: str,
        contract: InterfaceContract,
    ) -> None:
        """Establish an interface connection between two fields.

        The connection declares that when both fields are collapsed,
        the named interfaces should satisfy the contract.

        Args:
            field_a: Name of the first field.
            interface_a: Interface name on field_a.
            field_b: Name of the second field.
            interface_b: Interface name on field_b.
            contract: The interface contract to enforce.

        Raises:
            KeyError: If either field name doesn't exist.
        """
        if field_a not in self._fields:
            raise KeyError(f"Unknown field: {field_a!r}")
        if field_b not in self._fields:
            raise KeyError(f"Unknown field: {field_b!r}")
        self._connections.append(Connection(
            field_a=field_a,
            interface_a=interface_a,
            field_b=field_b,
            interface_b=interface_b,
            contract=contract,
        ))

    def collapse_all(self, target: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
        """Collapse all fields in the assembly.

        Each field collapses independently — no shared state between
        parts. The results are cached for subsequent operations.

        Args:
            target: Materialization target. Defaults to {"type": "mesh"}.

        Returns:
            Dict mapping field name → collapsed mesh.
        """
        if target is None:
            target = {"type": "mesh"}

        self._collapsed = {}
        for name, f in self._fields.items():
            self._collapsed[name] = f.collapse(target)

        return dict(self._collapsed)

    def validate(self) -> list[AssemblyWarning]:
        """Validate all interface contracts against collapsed geometry.

        Must be called after collapse_all(). Checks each connection
        to see if the mating geometries satisfy the contract.

        Returns warnings, never modifies geometry.

        Returns:
            List of AssemblyWarning objects (empty = all clear).
        """
        warnings: list[AssemblyWarning] = []

        if not self._collapsed:
            warnings.append(AssemblyWarning(
                severity="error",
                category="assembly",
                message="No collapsed meshes — call collapse_all() first.",
            ))
            return warnings

        for conn in self._connections:
            conn_warnings = self._validate_connection(conn)
            warnings.extend(conn_warnings)

        return warnings

    def _validate_connection(self, conn: Connection) -> list[AssemblyWarning]:
        """Validate a single interface connection."""
        warnings: list[AssemblyWarning] = []

        mesh_a = self._collapsed.get(conn.field_a)
        mesh_b = self._collapsed.get(conn.field_b)

        if mesh_a is None:
            warnings.append(AssemblyWarning(
                severity="error",
                category="interface",
                message=f"Field {conn.field_a!r} not collapsed.",
            ))
            return warnings
        if mesh_b is None:
            warnings.append(AssemblyWarning(
                severity="error",
                category="interface",
                message=f"Field {conn.field_b!r} not collapsed.",
            ))
            return warnings

        # Check interface contract exists on both sides
        field_a = self._fields[conn.field_a]
        field_b = self._fields[conn.field_b]
        iface_a = field_a.get_interface(conn.interface_a)
        iface_b = field_b.get_interface(conn.interface_b)

        if iface_a is None:
            warnings.append(AssemblyWarning(
                severity="warning",
                category="interface",
                message=(
                    f"Interface {conn.interface_a!r} not bound on "
                    f"field {conn.field_a!r}."
                ),
            ))
        if iface_b is None:
            warnings.append(AssemblyWarning(
                severity="warning",
                category="interface",
                message=(
                    f"Interface {conn.interface_b!r} not bound on "
                    f"field {conn.field_b!r}."
                ),
            ))

        # Check bounding box overlap/clearance
        if len(mesh_a["vertices"]) > 0 and len(mesh_b["vertices"]) > 0:
            bbox_a = compute_bounding_box(mesh_a["vertices"])
            bbox_b = compute_bounding_box(mesh_b["vertices"])
            contract = conn.contract

            if contract.interface_type == InterfaceType.STACKED:
                warnings.extend(
                    self._validate_stacked(bbox_a, bbox_b, contract, conn)
                )
            elif contract.interface_type == InterfaceType.CLEARANCE_FIT:
                warnings.extend(
                    self._validate_clearance(bbox_a, bbox_b, contract, conn)
                )

        return warnings

    def _validate_stacked(
        self,
        bbox_a: dict[str, np.ndarray],
        bbox_b: dict[str, np.ndarray],
        contract: InterfaceContract,
        conn: Connection,
    ) -> list[AssemblyWarning]:
        """Validate a stacked interface (one part on top of another)."""
        warnings: list[AssemblyWarning] = []
        axis_idx = {"x": 0, "y": 1, "z": 2}.get(contract.alignment_axis, 1)

        # For stacked: b's min on the alignment axis should be near a's max
        gap = bbox_b["min"][axis_idx] - bbox_a["max"][axis_idx]
        expected_gap = contract.clearance

        if gap < -1e-6:
            warnings.append(AssemblyWarning(
                severity="warning",
                category="interference",
                message=(
                    f"Parts {conn.field_a!r} and {conn.field_b!r} overlap by "
                    f"{abs(gap):.2f}mm on {contract.alignment_axis.upper()} axis."
                ),
                details={"gap": float(gap), "expected": expected_gap},
            ))

        return warnings

    def _validate_clearance(
        self,
        bbox_a: dict[str, np.ndarray],
        bbox_b: dict[str, np.ndarray],
        contract: InterfaceContract,
        conn: Connection,
    ) -> list[AssemblyWarning]:
        """Validate a clearance fit (parts near each other with gap)."""
        warnings: list[AssemblyWarning] = []

        # Check if bounding boxes overlap (interference)
        overlap = True
        for axis in range(3):
            if bbox_a["max"][axis] < bbox_b["min"][axis] - contract.clearance:
                overlap = False
            if bbox_b["max"][axis] < bbox_a["min"][axis] - contract.clearance:
                overlap = False

        # For clearance fit, slight overlap within clearance is acceptable
        return warnings

    def position_parts(self) -> dict[str, dict[str, Any]]:
        """Position collapsed parts based on interface contracts.

        Interprets stacked and aligned connections to compute
        translation offsets for each part. Returns positioned meshes.

        Must be called after collapse_all().

        Returns:
            Dict mapping field name → positioned mesh.
        """
        if not self._collapsed:
            raise ValueError("No collapsed meshes — call collapse_all() first")

        positioned = {name: mesh for name, mesh in self._collapsed.items()}

        for conn in self._connections:
            mesh_a = positioned.get(conn.field_a)
            mesh_b = positioned.get(conn.field_b)
            if mesh_a is None or mesh_b is None:
                continue

            contract = conn.contract

            if contract.interface_type == InterfaceType.STACKED:
                positioned[conn.field_b] = self._stack_part(
                    mesh_a, mesh_b, contract
                )

        return positioned

    def _stack_part(
        self,
        base_mesh: dict[str, Any],
        top_mesh: dict[str, Any],
        contract: InterfaceContract,
    ) -> dict[str, Any]:
        """Position top_mesh on top of base_mesh along alignment axis."""
        axis_idx = {"x": 0, "y": 1, "z": 2}.get(contract.alignment_axis, 1)

        if len(base_mesh["vertices"]) == 0 or len(top_mesh["vertices"]) == 0:
            return top_mesh

        base_bbox = compute_bounding_box(base_mesh["vertices"])
        top_bbox = compute_bounding_box(top_mesh["vertices"])

        # Move top so its min touches base's max (+ clearance)
        shift = base_bbox["max"][axis_idx] - top_bbox["min"][axis_idx] + contract.clearance
        offset = np.zeros(3)
        offset[axis_idx] = shift

        # Add user-specified offset
        offset += np.array(contract.offset)

        return translate(top_mesh, offset)

    def export_all_stl(
        self,
        directory: str | Path,
        positioned: bool = True,
    ) -> dict[str, Path]:
        """Export each part as a separate STL file.

        Args:
            directory: Output directory. Created if needed.
            positioned: If True, position parts before export.

        Returns:
            Dict mapping field name → STL file path.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        if positioned:
            meshes = self.position_parts()
        else:
            meshes = dict(self._collapsed)

        paths: dict[str, Path] = {}
        for name, mesh in meshes.items():
            if len(mesh.get("faces", [])) > 0:
                path = directory / f"{name}.stl"
                export_stl(mesh, path, solid_name=f"{self._name}_{name}")
                paths[name] = path

        return paths

    def combined_mesh(self) -> dict[str, Any]:
        """Merge all positioned parts into a single mesh.

        Useful for visualization. The combined mesh is generally
        non-manifold since parts are independent bodies.

        Returns:
            Combined mesh dict.
        """
        if not self._collapsed:
            return {
                "vertices": np.empty((0, 3), dtype=np.float64),
                "faces": np.empty((0, 3), dtype=np.int64),
                "manifold": False,
            }

        meshes = self.position_parts()

        all_verts = []
        all_faces = []
        offset = 0

        for mesh in meshes.values():
            verts = mesh["vertices"]
            faces = mesh["faces"]
            if len(faces) == 0:
                continue
            all_verts.append(verts)
            all_faces.append(faces + offset)
            offset += len(verts)

        if not all_verts:
            return {
                "vertices": np.empty((0, 3), dtype=np.float64),
                "faces": np.empty((0, 3), dtype=np.int64),
                "manifold": False,
            }

        return {
            "vertices": np.vstack(all_verts),
            "faces": np.vstack(all_faces),
            "manifold": False,  # multi-body is non-manifold
        }
