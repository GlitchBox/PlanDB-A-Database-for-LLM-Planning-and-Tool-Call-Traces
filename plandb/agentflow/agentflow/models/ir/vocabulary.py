"""Fixed vocabularies for the abstraction IR: variable types, operations, and field layouts."""

import re
from enum import Enum
from typing import Dict, FrozenSet, List, Optional, Tuple


class VariableType(str, Enum):
    ENTITY = "ENTITY"
    VALUE = "VALUE"
    RELATION = "RELATION"
    FUNCTION = "FUNCTION"


VARIABLE_PREFIX: Dict[VariableType, str] = {
    VariableType.ENTITY: "ENT",
    VariableType.VALUE: "VAL",
    VariableType.RELATION: "REL",
    VariableType.FUNCTION: "FUNC",
}
PREFIX_TO_TYPE: Dict[str, VariableType] = {p: t for t, p in VARIABLE_PREFIX.items()}
TYPE_ORDER: Dict[VariableType, int] = {t: i for i, t in enumerate(VariableType)}

VARIABLE_ID_RE = re.compile(r"^(ENT|VAL|REL|FUNC)_([1-9][0-9]*)$")
# A variable id written inside a concrete value, e.g. "np.linalg.eig(VAL_1)".
VARIABLE_ID_IN_TEXT_RE = re.compile(r"\b(ENT|VAL|REL|FUNC)_[1-9][0-9]*\b")

# Types that name an operator (a relation or function label) rather than an object.
# They may only fill their dedicated slots and are always supplied through runtime bindings.
OPERATOR_TYPES: FrozenSet[VariableType] = frozenset({VariableType.RELATION, VariableType.FUNCTION})
OPERAND_TYPES: FrozenSet[VariableType] = frozenset(set(VariableType) - OPERATOR_TYPES)

# Longest fact-argument or COMPUTE-input list the schema allows.
MAX_LIST_ITEMS = 10


class Operation(str, Enum):
    RESOLVE = "RESOLVE"  # the x such that all constraint facts hold
    COMPUTE = "COMPUTE"  # y = f(inputs)


OPERATION_ORDER: Dict[str, int] = {op.value: i for i, op in enumerate(Operation)}

# Field kinds used by the generic traversals in validation and canonicalization.
VAR = "var"      # a single variable reference
VARS = "vars"    # an ordered (positional) list of variable references
FACTS = "facts"  # an unordered collection of facts

FieldSpec = Tuple[str, str, Optional[FrozenSet[VariableType]]]

_RELATION = frozenset({VariableType.RELATION})
_FUNCTION = frozenset({VariableType.FUNCTION})

# Field order here is the canonical traversal order. The output field is always named "output".
OPERATION_FIELDS: Dict[str, List[FieldSpec]] = {
    Operation.RESOLVE.value: [("constraints", FACTS, None), ("output", VAR, OPERAND_TYPES)],
    Operation.COMPUTE.value: [
        ("function", VAR, _FUNCTION),
        ("inputs", VARS, OPERAND_TYPES),
        ("output", VAR, OPERAND_TYPES),
    ],
}

# The single fact form: {"predicate": REL_n, "arguments": [ordered operand ids]}.
FACT_FIELDS: List[FieldSpec] = [("predicate", VAR, _RELATION), ("arguments", VARS, OPERAND_TYPES)]


def variable_type_of(var_id: str) -> Optional[VariableType]:
    """Type implied by a variable id's prefix, or None if the id is malformed."""
    match = VARIABLE_ID_RE.match(var_id) if isinstance(var_id, str) else None
    return PREFIX_TO_TYPE[match.group(1)] if match else None


def variable_sort_key(var_id: str) -> Tuple[int, int]:
    match = VARIABLE_ID_RE.match(var_id)
    return TYPE_ORDER[PREFIX_TO_TYPE[match.group(1)]], int(match.group(2))


def next_variable_id(var_type: VariableType, used) -> str:
    """The next unused id of a type, given the ids already in use."""
    prefix = VARIABLE_PREFIX[var_type]
    numbers = [int(v.split("_")[1]) for v in used if variable_type_of(v) == var_type]
    return f"{prefix}_{max(numbers, default=0) + 1}"


def id_pattern(types) -> str:
    prefixes = "|".join(VARIABLE_PREFIX[t] for t in VariableType if t in set(types))
    return rf"^({prefixes})_[1-9][0-9]*$"
