"""Morphic Geometry — stateless natural-language geometric computation.

Geometry does not exist until language summons it.
"""

from morphic.constraints import Constraint, ConstraintGraph, ConstraintKind
from morphic.field import FieldState, MorphicField
from morphic.interface import Assembly, InterfaceContract, InterfaceType
from morphic.log import ConstraintDelta, diff, load, save
from morphic.parser import parse

__all__ = [
    "Assembly",
    "Constraint",
    "ConstraintDelta",
    "ConstraintGraph",
    "ConstraintKind",
    "FieldState",
    "InterfaceContract",
    "InterfaceType",
    "MorphicField",
    "diff",
    "load",
    "parse",
    "save",
]
