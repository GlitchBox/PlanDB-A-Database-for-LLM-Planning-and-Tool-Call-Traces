"""Deterministic validation of the abstraction IR (no LLM calls).

Layers:
1. schema and vocabulary  (`parse_operation`, `parse_abstract_query`, `parse_bindings`, `canonicalize_normalized_tools`)
2. reference and type     (`check_operation_types`, `check_query_references`)
3. abstract-query graph   (`repair_query_operations`, `check_query_graph`, `split_relation_arities`)
4. runtime bindings/state (`screen_binding`, `check_query_bindings`, `check_label`, `check_op_refs`)

Variables are never declared: a variable's type is implied by its id prefix.
"""

import copy
import heapq
import json
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

from pydantic import ValidationError

from agentflow.models.ir.schema import OPERATION_MODELS, AbstractGoal, Binding
from agentflow.models.ir.structure import (
    SELF_REFERENTIAL_OPERATIONS,
    format_path,
    inputs,
    iter_facts,
    iter_slots,
    references,
)
from agentflow.models.ir.vocabulary import (
    FACTS,
    OPERAND_TYPES,
    OPERATION_FIELDS,
    OPERATOR_TYPES,
    VARIABLE_ID_IN_TEXT_RE,
    VARIABLE_ID_RE,
    VARS,
    Operation,
    VariableType,
    next_variable_id,
    variable_type_of,
)


class IRErrorCode(str, Enum):
    SCHEMA_ERROR = "SCHEMA_ERROR"
    UNKNOWN_OPERATION = "UNKNOWN_OPERATION"
    INVALID_VARIABLE = "INVALID_VARIABLE"
    UNKNOWN_TOOL = "UNKNOWN_TOOL"
    TYPE_MISMATCH = "TYPE_MISMATCH"
    INVALID_OUTPUT = "INVALID_OUTPUT"
    INVALID_BINDING = "INVALID_BINDING"
    INVALID_LABEL = "INVALID_LABEL"
    INVALID_OP_REF = "INVALID_OP_REF"
    INVALID_DEPENDENCY_GRAPH = "INVALID_DEPENDENCY_GRAPH"


@dataclass(frozen=True)
class IRError:
    code: IRErrorCode
    path: str
    message: str

    def to_dict(self) -> Dict[str, str]:
        return {"code": self.code.value, "path": self.path, "message": self.message}

    def __str__(self) -> str:
        return f"{self.code.value} at {self.path}: {self.message}"


@dataclass
class ParsedQuery:
    """A schema-valid abstract query. `variables` are implied by the ids, in first-use order."""

    variables: Dict[str, VariableType]
    operations: List[dict]
    targets: List[str]
    warnings: List[str] = field(default_factory=list)
    relation_splits: Dict[str, str] = field(default_factory=dict)  # new REL id -> original REL id


def _schema_error(path: str, message: str) -> IRError:
    return IRError(IRErrorCode.SCHEMA_ERROR, path, message)


def _pydantic_errors(path: str, exc: ValidationError) -> List[IRError]:
    errors = []
    for err in exc.errors(include_url=False):
        loc = "".join(f"[{p}]" if isinstance(p, int) else f".{p}" for p in err["loc"])
        errors.append(_schema_error(path + loc, err["msg"]))
    return errors


def _type_names(types: Iterable[VariableType]) -> str:
    return ", ".join(t.value for t in VariableType if t in set(types))


def implied_types(var_ids: Iterable[str]) -> Dict[str, VariableType]:
    """Types of well-formed variable ids, in first-occurrence order."""
    types: Dict[str, VariableType] = {}
    for var in var_ids:
        var_type = variable_type_of(var)
        if var_type is not None:
            types.setdefault(var, var_type)
    return types


# ---------------------------------------------------------------------------
# Layer 1: schema and vocabulary
# ---------------------------------------------------------------------------

def parse_operation(raw: Any, path: str) -> Tuple[Optional[dict], List[IRError]]:
    """Validate one operation against the schema of its (exact) operation name."""
    if not isinstance(raw, dict):
        return None, [_schema_error(path, "operation must be a JSON object")]
    name = raw.get("operation")
    if name not in OPERATION_MODELS:
        legal = ", ".join(op.value for op in Operation)
        return None, [
            IRError(IRErrorCode.UNKNOWN_OPERATION, f"{path}.operation", f"{name!r} is not one of: {legal}")
        ]
    try:
        op = OPERATION_MODELS[name].model_validate(raw).model_dump(mode="json")
    except ValidationError as exc:
        return None, _pydantic_errors(path, exc)

    errors = []
    for fname, kind, _ in OPERATION_FIELDS[name]:
        if kind in (FACTS, VARS) and not op[fname]:
            errors.append(_schema_error(f"{path}.{fname}", "must not be empty"))
    for fname, i, fact in iter_facts(op):
        if not fact["arguments"]:
            errors.append(_schema_error(f"{path}.{fname}[{i}].arguments", "must not be empty"))
    for slot_path, var, _, _ in iter_slots(op):
        if not VARIABLE_ID_RE.match(var):
            errors.append(
                IRError(IRErrorCode.INVALID_VARIABLE, format_path(path, slot_path), f"{var!r} is not a variable id")
            )
    return (None if errors else op), errors


def parse_abstract_query(raw: Any, path: str = "abstract_query") -> Tuple[Optional[ParsedQuery], List[IRError]]:
    if raw is None:
        return None, [_schema_error(path, "abstract_query is missing")]
    if not isinstance(raw, dict):
        return None, [_schema_error(path, "must be a JSON object")]
    expected = {"operations", "targets"}
    errors = [_schema_error(f"{path}.{k}", "unexpected field") for k in sorted(set(raw) - expected)]
    errors += [_schema_error(f"{path}.{k}", "field required") for k in sorted(expected - set(raw))]
    if errors:
        return None, errors
    for key in sorted(expected):
        if not isinstance(raw[key], list):
            errors.append(_schema_error(f"{path}.{key}", "must be a list"))
    if errors:
        return None, errors

    operations: List[dict] = []
    warnings: List[str] = []
    seen_ops = set()
    for i, item in enumerate(raw["operations"]):
        op, op_errors = parse_operation(item, f"{path}.operations[{i}]")
        errors += op_errors
        if op is None:
            continue
        key = json.dumps(op, sort_keys=True)
        if key in seen_ops:
            warnings.append(f"{path}.operations[{i}]: dropped exact duplicate operation")
            continue
        seen_ops.add(key)
        operations.append(op)

    targets: List[str] = []
    for i, target in enumerate(raw["targets"]):
        tpath = f"{path}.targets[{i}]"
        if not isinstance(target, str):
            errors.append(_schema_error(tpath, "must be a variable id string"))
        elif not VARIABLE_ID_RE.match(target):
            errors.append(IRError(IRErrorCode.INVALID_VARIABLE, tpath, f"{target!r} is not a variable id"))
        elif target not in targets:
            targets.append(target)

    if errors:
        return None, errors
    variables = implied_types([v for op in operations for v in references(op)] + targets)
    return ParsedQuery(variables, operations, targets, warnings), []


def parse_bindings(raw: Any, path: str) -> Tuple[List[Tuple[str, str]], List[IRError]]:
    """Parse a list of {"variable", "value"} entries into the well-formed entries plus the errors
    for malformed ones. A missing field counts as an empty list."""
    if raw is None:
        return [], []
    if not isinstance(raw, list):
        return [], [_schema_error(path, "must be a list of {variable, value} objects")]
    entries, errors = [], []
    for i, item in enumerate(raw):
        try:
            binding = Binding.model_validate(item)
        except ValidationError as exc:
            errors += _pydantic_errors(f"{path}[{i}]", exc)
            continue
        if not VARIABLE_ID_RE.match(binding.variable):
            errors.append(
                IRError(IRErrorCode.INVALID_VARIABLE, f"{path}[{i}].variable",
                        f"{binding.variable!r} is not a variable id")
            )
            continue
        entries.append((binding.variable, binding.value))
    return entries, errors


def _tool_key(name: str) -> str:
    return "_".join(part.lower() for part in re.split(r"[ _]+", name.strip()) if part)


def canonicalize_normalized_tools(
    raw: Any, available_tools: Sequence[str], path: str = "normalized_tools"
) -> Tuple[Optional[List[str]], List[IRError]]:
    """Map to registered tool names (same space/underscore/case normalization as the Planner's
    tool_name handling), drop duplicates, and sort, since the collection is a set."""
    if not isinstance(raw, list) or not all(isinstance(t, str) for t in raw):
        return None, [_schema_error(path, "must be a list of tool names")]
    registry = {_tool_key(t): t for t in available_tools}
    tools, errors = set(), []
    for i, name in enumerate(raw):
        canonical = name if name in available_tools else registry.get(_tool_key(name))
        if canonical is None:
            errors.append(
                IRError(IRErrorCode.UNKNOWN_TOOL, f"{path}[{i}]", f"{name!r} is not an available tool")
            )
        else:
            tools.add(canonical)
    return (None if errors else sorted(tools)), errors


# ---------------------------------------------------------------------------
# Layer 2: reference and type
# ---------------------------------------------------------------------------

def check_operation_types(op: dict, path: str) -> List[IRError]:
    errors = []
    for slot_path, var, allowed, is_output in iter_slots(op):
        var_type = variable_type_of(var)
        if var_type not in allowed:
            code = IRErrorCode.INVALID_OUTPUT if is_output else IRErrorCode.TYPE_MISMATCH
            errors.append(
                IRError(code, format_path(path, slot_path),
                        f"{var} is {var_type.value}; {op['operation']} expects {_type_names(allowed)} here")
            )

    output = op["output"]
    mentioned = any(var == output for _, var, _, is_out in iter_slots(op) if not is_out)
    if op["operation"] in SELF_REFERENTIAL_OPERATIONS:
        if not mentioned:
            errors.append(
                IRError(IRErrorCode.INVALID_OUTPUT, f"{path}.output",
                        f"output {output} must appear in the constraints of {op['operation']}")
            )
    elif mentioned:
        errors.append(
            IRError(IRErrorCode.INVALID_OUTPUT, f"{path}.output",
                    f"output {output} of {op['operation']} must not also be one of its inputs")
        )
    return errors


def check_query_references(query: ParsedQuery, path: str = "abstract_query") -> List[IRError]:
    errors = []
    for i, op in enumerate(query.operations):
        errors += check_operation_types(op, f"{path}.operations[{i}]")
    for i, target in enumerate(query.targets):
        if query.variables[target] not in OPERAND_TYPES:
            errors.append(
                IRError(IRErrorCode.TYPE_MISMATCH, f"{path}.targets[{i}]",
                        f"{target} is {query.variables[target].value}; targets must be {_type_names(OPERAND_TYPES)}")
            )
    return errors


# ---------------------------------------------------------------------------
# Layer 3: abstract-query dependency graph
# ---------------------------------------------------------------------------

def producers_of(operations: Sequence[dict]) -> Dict[str, List[int]]:
    producers: Dict[str, List[int]] = {}
    for i, op in enumerate(operations):
        producers.setdefault(op["output"], []).append(i)
    return producers


def dependency_edges(operations: Sequence[dict]) -> List[List[int]]:
    """deps[i] = indices of the operations whose outputs operation i consumes."""
    producer = {var: idx[0] for var, idx in producers_of(operations).items()}
    return [sorted({producer[v] for v in inputs(op) if v in producer}) for op in operations]


def check_query_graph(query: ParsedQuery, path: str = "abstract_query") -> List[IRError]:
    errors = []
    if not query.targets:
        errors.append(IRError(IRErrorCode.INVALID_DEPENDENCY_GRAPH, f"{path}.targets", "at least one target is required"))
    for var, idx in producers_of(query.operations).items():
        if len(idx) > 1:
            where = ", ".join(f"operations[{i}]" for i in idx)
            errors.append(
                IRError(IRErrorCode.INVALID_DEPENDENCY_GRAPH, f"{path}.operations",
                        f"{var} has conflicting producers: {where}")
            )
    if errors:
        return errors

    deps = dependency_edges(query.operations)
    remaining = [len(d) for d in deps]
    consumers: Dict[int, List[int]] = {}
    for i, d in enumerate(deps):
        for j in d:
            consumers.setdefault(j, []).append(i)
    ready = [i for i, n in enumerate(remaining) if n == 0]
    heapq.heapify(ready)
    done = 0
    while ready:
        i = heapq.heappop(ready)
        done += 1
        for k in consumers.get(i, []):
            remaining[k] -= 1
            if remaining[k] == 0:
                heapq.heappush(ready, k)
    if done < len(query.operations):
        cyclic = ", ".join(f"operations[{i}]" for i, n in enumerate(remaining) if n > 0)
        errors.append(
            IRError(IRErrorCode.INVALID_DEPENDENCY_GRAPH, f"{path}.operations", f"dependency cycle among {cyclic}")
        )
    return errors


def split_relation_arities(
    operations: Sequence[dict], arity: Dict[str, int], used: Set[str]
) -> Tuple[List[dict], Dict[str, str], List[str]]:
    """A relation's identity is (label, number of arguments). A REL id used with a different number
    of arguments than its first use is replaced, at that use, by a new REL id for the same label.

    `arity` (REL id -> number of arguments) and `used` (ids in use) are updated in place.
    Returns the rewritten operations, {new REL id: original REL id}, and warnings.
    """
    operations = copy.deepcopy(list(operations))
    splits: Dict[str, str] = {}
    by_use: Dict[Tuple[str, int], str] = {}
    warnings = []
    for op in operations:
        for _, _, fact in iter_facts(op):
            rel, n = fact["predicate"], len(fact["arguments"])
            if arity.setdefault(rel, n) == n:
                continue
            if (rel, n) not in by_use:
                new = next_variable_id(VariableType.RELATION, used)
                used.add(new)
                arity[new] = n
                splits[new] = rel
                by_use[(rel, n)] = new
                warnings.append(
                    f"{rel} is used with {n} arguments but was first used with {arity[rel]}; this use is {new}"
                )
            fact["predicate"] = by_use[(rel, n)]
    return operations, splits, warnings


def relation_arities(operations: Sequence[dict]) -> Dict[str, int]:
    arity: Dict[str, int] = {}
    for op in operations:
        for _, _, fact in iter_facts(op):
            arity.setdefault(fact["predicate"], len(fact["arguments"]))
    return arity


def given_ids(entries: Sequence[Tuple[str, str]]) -> Set[str]:
    """Ids whose binding survives screening, ignoring whether the id is an operation output."""
    return {var for var, value in entries if screen_binding(var, value, False, True, "")[0] is not None}


def repair_operation(op: dict, bound: Set[str], produced: Set[str], path: str) -> Tuple[dict, List[str]]:
    """Repair one type-checked operation, given the ids that have values and the ids produced by
    some operation, instead of dropping a value or rejecting the operation:

    - Swapped RESOLVE output: the output has a value (so it is a given) and exactly one other
      argument of its facts has no value and is not produced; that argument becomes the output.
    - Unknown COMPUTE inputs: inputs with no value that no operation produces (e.g. the unknowns of
      a math problem, or leftovers of a capped runaway list) are dropped, unless none would remain.
    """
    if op["operation"] == Operation.RESOLVE.value and op["output"] in bound:
        unknown = [v for v in references(op) if v != op["output"] and variable_type_of(v) in OPERAND_TYPES
                   and v not in bound and v not in produced]
        if len(unknown) == 1:
            old, new = op["output"], unknown[0]
            return {**op, "output": new}, [
                f"{path}: swapped the RESOLVE output from {old} to {new}; {old} has a value, so it is a given"
            ]
    if op["operation"] == Operation.COMPUTE.value:
        unknown = [v for v in dict.fromkeys(op["inputs"]) if v not in bound and v not in produced]
        if unknown and len(unknown) < len(set(op["inputs"])):
            return {**op, "inputs": [v for v in op["inputs"] if v not in unknown]}, [
                f"{path}: dropped {', '.join(unknown)} from the COMPUTE inputs; "
                f"no value is given and no operation produces them"
            ]
    return op, []


def repair_query_operations(query: ParsedQuery, bound: Set[str], path: str = "abstract_query") -> None:
    """Apply `repair_operation` to every operation (RESOLVE swaps first, since they change which
    ids are produced), keep the targets on the swapped outputs, and refresh the implied types."""
    swapped: Dict[str, str] = {}
    for kind in (Operation.RESOLVE.value, Operation.COMPUTE.value):
        for i, op in enumerate(query.operations):
            if op["operation"] != kind:
                continue
            produced = {o["output"] for j, o in enumerate(query.operations) if j != i}
            repaired, warnings = repair_operation(op, bound, produced, f"{path}.operations[{i}]")
            if repaired["output"] != op["output"]:
                swapped[op["output"]] = repaired["output"]
            query.operations[i] = repaired
            query.warnings += warnings
    query.targets = list(dict.fromkeys(swapped.get(t, t) for t in query.targets))
    query.variables = implied_types([v for op in query.operations for v in references(op)] + query.targets)


def validate_abstract_query(
    raw: Any, entries: Sequence[Tuple[str, str]], path: str = "abstract_query"
) -> Tuple[Optional[ParsedQuery], List[IRError]]:
    """Layers 1-3 on the reusable IR. Each layer only runs if the previous one passed. `entries`
    (the parsed initial bindings) tell `repair_query_operations` which ids are givens."""
    query, errors = parse_abstract_query(raw, path)
    if errors:
        return None, errors
    errors = check_query_references(query, path)
    if errors:
        return None, errors
    repair_query_operations(query, given_ids(entries), path)
    errors = check_query_graph(query, path)
    if errors:
        return None, errors
    operations, splits, warnings = split_relation_arities(query.operations, {}, set(query.variables))
    if splits:
        query.operations = operations
        query.variables.update({new: VariableType.RELATION for new in splits})
        query.relation_splits = splits
        query.warnings += warnings
    return query, []


# ---------------------------------------------------------------------------
# Layer 4: runtime bindings and state consistency
# ---------------------------------------------------------------------------

def normalize_binding_value(var_type: VariableType, value: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (normalized value, None) or (None, reason). Relation and function bindings are
    symbolic labels and are normalized to UPPER_SNAKE_CASE."""
    text = value.strip()
    if not text:
        return None, "binding value is empty"
    if VARIABLE_ID_RE.match(text):
        return None, f"binding value {text!r} is a variable id, not a concrete value"
    if var_type in OPERATOR_TYPES:
        label = re.sub(r"[\W_]+", "_", text).strip("_").upper()
        if not label:
            return None, f"{var_type.value} binding {text!r} is not a symbolic label"
        return label, None
    return text, None


def _tool_words(name: str) -> List[str]:
    words = [w for w in re.split(r"[\W_]+", name.upper()) if w]
    return words[:-1] if words and words[-1] == "TOOL" else words


def _contains(words: Sequence[str], part: Sequence[str]) -> bool:
    return any(list(words[i:i + len(part)]) == list(part) for i in range(len(words) - len(part) + 1))


def check_label(label: str, tools: Sequence[str]) -> Optional[str]:
    """Rejection reason for a normalized RELATION/FUNCTION label that names an available tool, else None."""
    words = [w for w in label.split("_") if w]
    for tool in tools:
        tool_words = _tool_words(tool)
        if tool_words and (words == tool_words or (len(words) >= 2 and _contains(tool_words, words))
                           or _contains(words, tool_words)):
            return f"label {label} names the tool {tool}"
    return None


def screen_binding(var: str, value: str, is_output: bool, is_used: bool, owner: str) -> Tuple[Optional[str], Optional[str]]:
    """Return (normalized value, None), or (None, warning) for a binding that must be dropped.

    Shared by initial bindings (owner "query") and binding updates (owner "goal").
    """
    if not value.strip():
        return None, f"dropped the empty value for {var}"
    if is_output:
        return None, f"dropped the binding for the {owner} output {var}; outputs are filled in after execution"
    if not is_used:
        return None, f"dropped the binding for {var}, which the {owner} does not use"
    if VARIABLE_ID_IN_TEXT_RE.search(value):
        return None, f"dropped the value {value!r} for {var}; values must not contain variable ids"
    normalized, reason = normalize_binding_value(variable_type_of(var), value)
    if reason:
        return None, f"dropped the binding for {var}: {reason}"
    return normalized, None


def check_query_bindings(
    query: ParsedQuery,
    entries: Sequence[Tuple[str, str]],
    tools: Sequence[str] = (),
    path: str = "initial_bindings",
) -> Tuple[Dict[str, str], List[IRError], List[str]]:
    """Repair, then check, the initial bindings of a validated query.

    Bad bindings are dropped with a warning, as for goals: empty values, operation outputs, ids the
    query does not use, values containing a variable id, unusable labels, and a second value for
    the same id. Rejected: labels naming a tool, and inputs that still have no value.
    """
    produced = set(producers_of(query.operations))
    warnings: List[str] = []
    errors: List[IRError] = []
    bindings: Dict[str, str] = {}
    index: Dict[str, int] = {}
    for i, (var, value) in enumerate(entries):
        bpath = f"{path}[{i}]"
        used = var in query.variables and var not in query.relation_splits
        normalized, dropped = screen_binding(var, value, var in produced, used, "query")
        if dropped:
            warnings.append(f"{bpath}: {dropped}")
            continue
        if var in bindings:
            if bindings[var] != normalized:
                warnings.append(f"{bpath}: dropped the second value {normalized!r} for {var}")
            continue
        bindings[var] = normalized
        index[var] = i

    for var in list(bindings):
        if query.variables[var] in OPERATOR_TYPES:
            reason = check_label(bindings[var], tools)
            if reason:
                errors.append(IRError(IRErrorCode.INVALID_LABEL, f"{path}[{index[var]}].value", reason))
    for new, original in query.relation_splits.items():
        if original in bindings:
            bindings[new] = bindings[original]

    for i, op in enumerate(query.operations):
        for var in inputs(op):
            if var not in produced and var not in bindings:
                errors.append(
                    IRError(IRErrorCode.INVALID_BINDING, f"abstract_query.operations[{i}]",
                            f"input {var} is neither produced by an operation nor initially bound")
                )
    for i, target in enumerate(query.targets):
        if target not in produced and target not in bindings:
            errors.append(
                IRError(IRErrorCode.INVALID_DEPENDENCY_GRAPH, f"abstract_query.targets[{i}]",
                        f"unresolved target {target} is not produced by any operation")
            )
    return bindings, errors, warnings


def check_op_refs(
    raw: Any, operations: Sequence[dict], known: Set[str], path: str = "abstract_goal"
) -> Tuple[List[int], List[IRError], List[str]]:
    """Validate the query operations (by index) that a goal says its sub-goal covers.

    Returns (the distinct indices in query order, errors, warnings). The canonical query order is
    topological, so each listed operation's inputs must be known (`known`) or produced by an
    operation listed before it. The listed operations need not be connected: one tool call may
    resolve independent operations (e.g. the directors of two films). Indices that name no query
    operation are dropped with a warning; the goal fails only if none remain.
    """
    if raw is None:
        return [], [_schema_error(path, "abstract_goal is missing")], []
    try:
        refs = AbstractGoal.model_validate(raw).op_refs
    except ValidationError as exc:
        return [], _pydantic_errors(path, exc), []
    rpath = f"{path}.op_refs"
    if not refs:
        return [], [IRError(IRErrorCode.INVALID_OP_REF, rpath, "no query operation covers this step")], []
    unknown = [r for r in refs if r >= len(operations)]
    if len(unknown) == len(refs):
        return [], [IRError(IRErrorCode.INVALID_OP_REF, rpath,
                            f"{unknown} name no query operation (there are {len(operations)})")], []
    warnings = [f"{rpath}: dropped {unknown}, which name no query operation (there are {len(operations)})"] if unknown else []
    refs = [r for r in refs if r < len(operations)]
    if len(set(refs)) < len(refs):
        warnings.append(f"{rpath}: dropped repeated operations")
    order = sorted(set(refs))

    errors: List[IRError] = []
    available = set(known)
    for i in order:
        missing = [v for v in inputs(operations[i]) if v not in available]
        if missing:
            errors.append(IRError(IRErrorCode.INVALID_OP_REF, rpath,
                                  f"operation [{i}] needs {', '.join(missing)}, which is neither known "
                                  f"nor produced by another listed operation"))
        available.add(operations[i]["output"])

    return order, errors, warnings
