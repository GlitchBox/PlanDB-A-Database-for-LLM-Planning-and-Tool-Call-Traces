"""Runtime binding environment, the validate -> canonicalize pipelines for query and goal IR, and
the abstraction tree that a query and its goals form during one inference.

Abstraction failures never raise: results carry `valid=False` plus deterministic errors, so the
ordinary AgentFlow output is unaffected.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from agentflow.models.ir.canonical import (
    canonical_query_dict,
    canonicalize_graph,
    canonicalize_query,
    ir_fingerprint,
    rename_bindings,
    serialize_ir,
)
from agentflow.models.ir.structure import inputs, iter_facts, references
from agentflow.models.ir.validation import (
    IRError,
    canonicalize_normalized_tools,
    check_op_refs,
    check_query_bindings,
    implied_types,
    parse_bindings,
    screen_binding,
    validate_abstract_query,
)
from agentflow.models.ir.vocabulary import Operation, VariableType, variable_sort_key


class RuntimeBindings:
    """B : AbstractVariable -> ConcreteValue for the current inference only.

    Keys are the canonical abstract_query ids; never embedded into reusable IR. `operations` are
    the canonical query operations, in their (topological) canonical order.
    """

    def __init__(self) -> None:
        self.types: Dict[str, VariableType] = {}
        self.values: Dict[str, str] = {}
        self.operations: List[dict] = []

    @classmethod
    def from_query_abstraction(cls, abstraction: "QueryAbstraction") -> "RuntimeBindings":
        env = cls()
        query = abstraction.abstract_query
        if query is not None:
            env.types.update(implied_types([v for op in query["operations"] for v in references(op)]
                                           + query["targets"]))
            env.values.update(abstraction.initial_bindings)
            env.operations = list(query["operations"])
        return env

    def missing_inputs(self, op: dict) -> List[str]:
        return [v for v in inputs(op) if v not in self.values]

    def bind_output(self, var: str, value: str) -> Optional[str]:
        """Bind an operation output. A different value for an already-bound output overwrites it
        and clears every output that depends on it; returns a warning in that case."""
        previous = self.values.get(var)
        self.values[var] = value
        if previous is None or previous == value:
            return None
        cleared, stale = [], {var}
        for op in self.operations:
            if op["output"] not in stale and stale & set(inputs(op)):
                stale.add(op["output"])
                if self.values.pop(op["output"], None) is not None:
                    cleared.append(op["output"])
        return (f"{var} was {previous!r} and is now {value!r}"
                + (f"; cleared the dependent values of {', '.join(cleared)}" if cleared else ""))

    def to_dict(self) -> Dict[str, Any]:
        order = sorted(self.types, key=variable_sort_key)
        return {
            "variables": {v: self.types[v].value for v in order},
            "bindings": {v: self.values[v] for v in order if v in self.values},
        }


def _shown(var: str, values: Dict[str, str]) -> str:
    return f"{var} = {json.dumps(values[var], ensure_ascii=False)}" if var in values else var


def render_operation(op: dict, values: Dict[str, str]) -> str:
    """E.g. RESOLVE[DIRECTED_BY(ENT_1 = "Let's Make Money", ENT_3)] → ENT_3, with known values shown."""
    if op["operation"] == Operation.RESOLVE.value:
        facts = "; ".join(
            f"{values.get(fact['predicate'], fact['predicate'])}({', '.join(_shown(a, values) for a in fact['arguments'])})"
            for _, _, fact in iter_facts(op)
        )
        return f"RESOLVE[{facts}] → {op['output']}"
    args = ", ".join(_shown(a, values) for a in op["inputs"])
    return f"COMPUTE({values.get(op['function'], op['function'])}, [{args}]) → {op['output']}"


def describe_output(op: dict, values: Dict[str, str], unknowns: Sequence[str] = ()) -> str:
    """What an operation's output stands for, in "a REL b" form, e.g.
    'ENT_3, such that "Let's Make Money" DIRECTED_BY ENT_3'. The output and `unknowns` (the
    outputs being resolved in the same step) are shown as ids even when they already have a value;
    an existing value of the output is added as its current value (a double-check)."""
    shown_as_ids = set(unknowns) | {op["output"]}

    def term(var: str) -> str:
        return json.dumps(values[var], ensure_ascii=False) if var in values and var not in shown_as_ids else var

    current = f' (current value: {json.dumps(values[op["output"]], ensure_ascii=False)})' if op["output"] in values else ""

    if op["operation"] == Operation.RESOLVE.value:
        facts = []
        for _, _, fact in iter_facts(op):
            label, args = values.get(fact["predicate"], fact["predicate"]), fact["arguments"]
            facts.append(f"{term(args[0])} {label} {term(args[1])}" if len(args) == 2
                         else f"{label}({', '.join(term(a) for a in args)})")
        return f"{op['output']}, such that {' and '.join(facts)}{current}"
    return f"{op['output']} = {values.get(op['function'], op['function'])}({', '.join(term(a) for a in op['inputs'])}){current}"


@dataclass
class QueryAbstraction:
    valid: bool = False
    abstract_query: Optional[dict] = None
    normalized_tools: Optional[List[str]] = None
    initial_bindings: Dict[str, str] = field(default_factory=dict)
    variable_renaming: Dict[str, str] = field(default_factory=dict)
    serialized: Optional[str] = None
    fingerprint: Optional[str] = None
    errors: List[IRError] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "abstract_query": self.abstract_query,
            "normalized_tools": self.normalized_tools,
            "initial_bindings": self.initial_bindings,
            "variable_renaming": self.variable_renaming,
            "serialized": self.serialized,
            "fingerprint": self.fingerprint,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": self.warnings,
            "raw": self.raw,
        }


@dataclass
class GoalAbstraction:
    valid: bool = False
    op_refs: List[int] = field(default_factory=list)                # indices of the covered query operations
    outputs: List[str] = field(default_factory=list)                # runtime ids the step should resolve
    abstract_goal: Optional[dict] = None                            # canonical covered sub-graph
    variable_map: Dict[str, str] = field(default_factory=dict)      # canonical goal id -> runtime id
    bindings: Dict[str, str] = field(default_factory=dict)          # canonical goal id -> known value
    resolved: Dict[str, str] = field(default_factory=dict)          # runtime output id -> value from the verifier
    serialized: Optional[str] = None
    fingerprint: Optional[str] = None
    errors: List[IRError] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    raw: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "valid": self.valid,
            "op_refs": self.op_refs,
            "outputs": self.outputs,
            "abstract_goal": self.abstract_goal,
            "variable_map": self.variable_map,
            "bindings": self.bindings,
            "resolved": self.resolved,
            "serialized": self.serialized,
            "fingerprint": self.fingerprint,
            "errors": [e.to_dict() for e in self.errors],
            "warnings": self.warnings,
            "raw": self.raw,
        }


def build_query_abstraction(
    abstract_query: Any,
    initial_bindings: Any,
    normalized_tools: Any,
    available_tools: Sequence[str],
) -> QueryAbstraction:
    result = QueryAbstraction(
        raw={
            "abstract_query": abstract_query,
            "initial_bindings": initial_bindings,
            "normalized_tools": normalized_tools,
        }
    )
    result.normalized_tools, tool_errors = canonicalize_normalized_tools(normalized_tools, available_tools)

    warnings: List[str] = []
    # Malformed binding entries are dropped like any other bad binding.
    entries, binding_errors = parse_bindings(initial_bindings, "initial_bindings")
    query, errors = validate_abstract_query(abstract_query, entries)
    if not errors:
        bindings, errors, warnings = check_query_bindings(query, entries, available_tools)
        warnings = [f"dropped malformed binding: {e}" for e in binding_errors] + warnings
    result.errors = tool_errors + errors
    if errors:
        return result

    graph = canonicalize_query(query)
    result.warnings = list(query.warnings) + warnings
    result.abstract_query = canonical_query_dict(graph)
    result.initial_bindings = rename_bindings(bindings, graph.renaming)
    result.variable_renaming = graph.renaming
    if tool_errors:
        return result

    result.valid = True
    reusable = {"abstract_query": result.abstract_query, "normalized_tools": result.normalized_tools}
    result.serialized = serialize_ir(reusable)
    result.fingerprint = ir_fingerprint(reusable)
    return result


def build_goal_abstraction(abstract_goal: Any, env: RuntimeBindings) -> GoalAbstraction:
    """Validate the query operations a goal covers (R10) and canonicalize the covered sub-graph,
    which is the reusable form of the step (an MCT edge, together with the tool)."""
    result = GoalAbstraction(raw={"abstract_goal": abstract_goal})
    refs, errors, warnings = check_op_refs(abstract_goal, env.operations, set(env.values))
    result.errors, result.warnings = errors, warnings
    if errors:
        return result

    operations = [env.operations[i] for i in refs]
    outputs = [op["output"] for op in operations]
    graph = canonicalize_graph(implied_types(v for op in operations for v in references(op)), operations, outputs)
    known = {v: env.values[v] for v in graph.renaming if v in env.values and v not in outputs}
    result.valid = True
    result.op_refs = refs
    result.outputs = outputs
    result.abstract_goal = canonical_query_dict(graph)
    result.variable_map = {new: old for old, new in sorted(graph.renaming.items(), key=lambda kv: variable_sort_key(kv[1]))}
    result.bindings = rename_bindings(known, graph.renaming)
    result.serialized = serialize_ir(result.abstract_goal)
    result.fingerprint = ir_fingerprint(result.abstract_goal)
    return result


class AbstractionTree:
    """The tree that a query and its goals form during one inference (R20).

    - No valid query → no tree ("none"), and no goals are generated.
    - Each accepted goal is a node; the first failed goal freezes the tree ("frozen"): the nodes so
      far are kept, and no further goals are generated, since later nodes would be disconnected.
    - The verifier binds the outputs of the latest goal (R11), which makes later operations ready.
    """

    def __init__(self, query: QueryAbstraction) -> None:
        self.query = query
        self.env = RuntimeBindings.from_query_abstraction(query) if query.valid else RuntimeBindings()
        self.status = "active" if query.valid else "none"
        self.reason: Optional[str] = None if query.valid else "query invalid"
        self.frozen_at: Optional[int] = None
        self.nodes: Dict[int, GoalAbstraction] = {}
        self.pending: Optional[GoalAbstraction] = None

    @property
    def active(self) -> bool:
        return self.status == "active"

    def add_goal(self, abstract_goal: Any, step: int) -> Optional[GoalAbstraction]:
        """Validate a goal against the tree; None when the tree is not active."""
        if not self.active:
            return None
        goal = build_goal_abstraction(abstract_goal, self.env)
        if goal.valid:
            self.nodes[step] = goal
            self.pending = goal
        else:
            self.status, self.frozen_at, self.pending = "frozen", step, None
            self.reason = "; ".join(str(e) for e in goal.errors)
        return goal

    def output_requests(self) -> List[Tuple[str, str]]:
        """(output id, what it stands for) for each output the latest goal should resolve."""
        if self.pending is None:
            return []
        operations = [self.env.operations[i] for i in self.pending.op_refs]
        outputs = [op["output"] for op in operations]
        return [(op["output"], describe_output(op, self.env.values, outputs)) for op in operations]

    def apply_output_values(self, entries: Sequence[Tuple[str, str]]) -> Tuple[Dict[str, str], List[str]]:
        """Bind the verifier's values for the latest goal's outputs. Values for other ids and
        unusable values are dropped; a missing value leaves that output unresolved (it stays ready)."""
        goal, self.pending = self.pending, None
        if goal is None:
            return {}, [f"dropped the values for {', '.join(v for v, _ in entries)}: no goal is waiting for them"] if entries else []
        bound: Dict[str, str] = {}
        warnings: List[str] = []
        for var, value in entries:
            if var not in goal.outputs:
                warnings.append(f"dropped the value for {var}, which this step does not resolve")
                continue
            normalized, dropped = screen_binding(var, value, False, True, "step")
            if dropped:
                warnings.append(dropped)
                continue
            if var in bound:
                continue
            changed = self.env.bind_output(var, normalized)
            if changed:
                warnings.append(changed)
            bound[var] = normalized
        goal.resolved.update(bound)
        return bound, warnings

    def to_dict(self) -> Dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "frozen_at": self.frozen_at,
            "nodes": {step: goal.to_dict() for step, goal in self.nodes.items()},
            "runtime_bindings": self.env.to_dict(),
        }
