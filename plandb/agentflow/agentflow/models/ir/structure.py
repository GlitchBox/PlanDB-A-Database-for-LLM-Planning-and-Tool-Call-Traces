"""Generic traversal over validated operation dicts, driven by the field layouts in `vocabulary`."""

from typing import Dict, FrozenSet, Iterator, List, Optional, Sequence, Tuple, Union

from agentflow.models.ir.vocabulary import (
    FACT_FIELDS,
    FACTS,
    OPERATION_FIELDS,
    VAR,
    Operation,
    VariableType,
)

Path = Tuple[Union[str, int], ...]
Slot = Tuple[Path, str, FrozenSet[VariableType], bool]

# Operations whose output is one of the unknowns mentioned in their own constraints.
SELF_REFERENTIAL_OPERATIONS = frozenset({Operation.RESOLVE.value})


def fact_fields(op: dict) -> List[str]:
    return [name for name, kind, _ in OPERATION_FIELDS[op["operation"]] if kind == FACTS]


def iter_slots(op: dict, fact_orders: Optional[Dict[str, Sequence[int]]] = None) -> Iterator[Slot]:
    """Yield (path, variable id, allowed types, is_output_field) in canonical field order.

    Paths use the original fact indices; `fact_orders` only changes the visiting order of facts.
    """
    for name, kind, allowed in OPERATION_FIELDS[op["operation"]]:
        if kind == VAR:
            yield (name,), op[name], allowed, name == "output"
        elif kind == FACTS:
            facts = op[name]
            order = fact_orders[name] if fact_orders and name in fact_orders else range(len(facts))
            for i in order:
                fact = facts[i]
                for fname, fkind, fallowed in FACT_FIELDS:
                    if fkind == VAR:
                        yield (name, i, fname), fact[fname], fallowed, False
                    else:
                        for j, var in enumerate(fact[fname]):
                            yield (name, i, fname, j), var, fallowed, False
        else:
            for i, var in enumerate(op[name]):
                yield (name, i), var, allowed, False


def iter_facts(op: dict) -> Iterator[Tuple[str, int, dict]]:
    """Yield (field name, index, fact) for every fact of an operation."""
    for name in fact_fields(op):
        for i, fact in enumerate(op[name]):
            yield name, i, fact


def references(op: dict) -> List[str]:
    """Distinct variables referenced by an operation, in first-occurrence order."""
    seen: Dict[str, None] = {}
    for _, var, _, _ in iter_slots(op):
        seen.setdefault(var, None)
    return list(seen)


def inputs(op: dict) -> List[str]:
    """Distinct variables an operation depends on: every reference except its own output."""
    return [var for var in references(op) if var != op["output"]]


def format_path(prefix: str, path: Path) -> str:
    text = prefix
    for part in path:
        text += f"[{part}]" if isinstance(part, int) else f".{part}"
    return text
