"""Deterministic, purely structural canonicalization and serialization of validated IR.

Variables are first given name-independent structural colors by iterative refinement over the
operation graph (type, target/produced flags, and the positions in which each variable is used
or produced). Colors drive every ordering decision (independent-operation tie-breaks and the
order of set-like fact lists), so the canonical form does not depend on the variable names or
list orders the LLM happened to emit. Variables are then renamed per type by first occurrence
in the canonical traversal. Types are implied by the id prefixes.
"""

import hashlib
import heapq
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from agentflow.models.ir.structure import fact_fields, iter_slots
from agentflow.models.ir.validation import ParsedQuery, dependency_edges, implied_types
from agentflow.models.ir.vocabulary import (
    FACT_FIELDS,
    FACTS,
    OPERATION_FIELDS,
    OPERATION_ORDER,
    TYPE_ORDER,
    VAR,
    VARIABLE_PREFIX,
    VariableType,
    variable_sort_key,
)


def serialize_ir(obj: Any) -> str:
    """Compact JSON with fixed key order: equal canonical objects serialize identically."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def ir_fingerprint(obj: Any) -> str:
    return hashlib.sha256(serialize_ir(obj).encode("utf-8")).hexdigest()


def _dumps(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"))


def _rank(signatures: Mapping[str, str]) -> Dict[str, int]:
    order = {sig: i for i, sig in enumerate(sorted(set(signatures.values())))}
    return {var: order[sig] for var, sig in signatures.items()}


def _fact_key(fact: dict, color: Mapping[str, int], output: str) -> str:
    encoded: List[Any] = []
    for name, kind, _ in FACT_FIELDS:
        values = [fact[name]] if kind == VAR else fact[name]
        encoded.append(["OUT" if v == output else color[v] for v in values])
    return _dumps(encoded)


def _fact_orders(op: dict, color: Mapping[str, int]) -> Dict[str, List[int]]:
    orders = {}
    for name in fact_fields(op):
        keys = [_fact_key(fact, color, op["output"]) for fact in op[name]]
        orders[name] = sorted(range(len(keys)), key=lambda i: (keys[i], i))
    return orders


def _signature(op: dict, color: Mapping[str, int]) -> Tuple[str, List[Tuple[str, str]]]:
    """Name-independent encoding of an operation, plus the role of every variable occurrence."""
    orders = _fact_orders(op, color)
    position = {name: {orig: pos for pos, orig in enumerate(order)} for name, order in orders.items()}
    local: Dict[str, int] = {}
    encoded: List[Any] = [OPERATION_ORDER[op["operation"]]]
    roles = []
    for path, var, _, _ in iter_slots(op, orders):
        if len(path) > 2:
            path = (path[0], position[path[0]][path[1]]) + path[2:]
        local.setdefault(var, len(local))
        role = _dumps(list(path))
        encoded.append([role, color[var], local[var], var == op["output"]])
        roles.append((var, role))
    return _dumps(encoded), roles


def _structural_colors(
    types: Mapping[str, VariableType], operations: Sequence[dict], targets: Set[str]
) -> Dict[str, int]:
    produced = {op["output"] for op in operations}
    color = _rank({v: _dumps([TYPE_ORDER[t], v in targets, v in produced]) for v, t in types.items()})
    for _ in range(len(types) + 1):
        occurrences: Dict[str, List[str]] = {v: [] for v in types}
        for op in operations:
            sig, roles = _signature(op, color)
            for var, role in roles:
                occurrences[var].append(_dumps([sig, role]))
        refined = _rank({v: _dumps([color[v], sorted(occurrences[v])]) for v in types})
        # Refinement only ever splits classes, so an unchanged class count means a fixed point.
        if len(set(refined.values())) == len(set(color.values())):
            return refined
        color = refined
    return color


def _operation_order(operations: Sequence[dict], color: Mapping[str, int],
                     tie_keys: Optional[Sequence[str]] = None) -> List[int]:
    """Topological order; independent operations are ordered by operation enum order, then the
    canonical input/reference signature, then the canonical output signature, then `tie_keys`
    (if given), then their position in `operations`."""
    deps = dependency_edges(operations)
    keys = []
    for i, op in enumerate(operations):
        sig, _ = _signature(op, color)
        out = op["output"]
        keys.append((OPERATION_ORDER[op["operation"]], sig, _dumps([color[out]]),
                     tie_keys[i] if tie_keys is not None else "", i))
    remaining = [len(d) for d in deps]
    consumers: Dict[int, List[int]] = {}
    for i, d in enumerate(deps):
        for j in d:
            consumers.setdefault(j, []).append(i)
    ready = [keys[i] for i, n in enumerate(remaining) if n == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        i = heapq.heappop(ready)[-1]
        order.append(i)
        for k in consumers.get(i, []):
            remaining[k] -= 1
            if remaining[k] == 0:
                heapq.heappush(ready, keys[k])
    if len(order) != len(operations):
        raise ValueError("cannot canonicalize a cyclic dependency graph")
    return order


def _rename_operation(op: dict, renaming: Mapping[str, str], orders: Mapping[str, List[int]]) -> dict:
    renamed: Dict[str, Any] = {"operation": op["operation"]}
    for name, kind, _ in OPERATION_FIELDS[op["operation"]]:
        if kind == VAR:
            renamed[name] = renaming[op[name]]
        elif kind == FACTS:
            facts, seen = [], set()
            for i in orders[name]:
                fact = op[name][i]
                new_fact = {
                    fname: renaming[fact[fname]] if fkind == VAR else [renaming[v] for v in fact[fname]]
                    for fname, fkind, _ in FACT_FIELDS
                }
                key = serialize_ir(new_fact)
                if key not in seen:
                    seen.add(key)
                    facts.append(new_fact)
            renamed[name] = facts
        else:
            renamed[name] = [renaming[v] for v in op[name]]
    return renamed


@dataclass
class CanonicalGraph:
    operations: List[dict]
    targets: List[str]
    renaming: Dict[str, str]  # original id -> canonical id
    order: List[int] = field(default_factory=list)  # canonical position -> index in the input operations


def canonicalize_graph(
    types: Mapping[str, VariableType], operations: Sequence[dict], targets: Sequence[str],
    tie_keys: Optional[Sequence[str]] = None,
) -> CanonicalGraph:
    """`tie_keys` (one per operation) orders operations the structure cannot tell apart; without
    them, the input order does (canonicalize_query never passes them)."""
    color = _structural_colors(types, operations, set(targets))
    order = _operation_order(operations, color, tie_keys)
    ordered = [operations[i] for i in order]

    renaming: Dict[str, str] = {}
    counters = {t: 0 for t in VariableType}

    def visit(var: str) -> None:
        if var not in renaming:
            counters[types[var]] += 1
            renaming[var] = f"{VARIABLE_PREFIX[types[var]]}_{counters[types[var]]}"

    fact_orders = []
    for op in ordered:
        orders = _fact_orders(op, color)
        fact_orders.append(orders)
        for _, var, _, _ in iter_slots(op, orders):
            visit(var)
    declared_position = {v: i for i, v in enumerate(types)}
    for var in sorted(targets, key=lambda v: (color[v], declared_position[v])):
        visit(var)

    new_ops = [_rename_operation(op, renaming, orders) for op, orders in zip(ordered, fact_orders)]
    return CanonicalGraph(
        operations=new_ops,
        targets=sorted({renaming[t] for t in targets}, key=variable_sort_key),
        renaming=renaming,
        order=order,
    )


def canonical_query_dict(graph: CanonicalGraph) -> dict:
    return {"operations": graph.operations, "targets": graph.targets}


def canonicalize_query(query: ParsedQuery) -> CanonicalGraph:
    return canonicalize_graph(query.variables, query.operations, query.targets)


def rename_bindings(bindings: Mapping[str, str], renaming: Mapping[str, str]) -> Dict[str, str]:
    renamed = {renaming[var]: value for var, value in bindings.items() if var in renaming}
    return {var: renamed[var] for var in sorted(renamed, key=variable_sort_key)}
