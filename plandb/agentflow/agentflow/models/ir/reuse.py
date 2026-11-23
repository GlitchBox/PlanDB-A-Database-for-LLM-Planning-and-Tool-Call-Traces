"""Reuse of stored abstraction trees (the tree reuse experiment).

The store is built once from a baseline run without reuse (`build_store`). Every eligible question
(a valid abstract query, at least one tree node, and a score) contributes its path: for each step,
the query operations the step covered (op_refs) and the tool. Paths with the same fingerprint are
merged into one tree, in which a node is identified by its parent and its step, so identical steps
from different questions become one node. Each node lists the questions that passed through it.
A step whose tool was not recognised ran no tool, so it is left out of the path and the next step
attaches to the one before it. The store holds no concrete values, and a run never writes to it.

A store built with bindings (`build_store(..., bindings=True)`) also keeps on each edge the REL/FUNC
values of the operations the step covered (never ENT/VAL values), and these values are part of the
node id: every path is one that questions with the same functions took from the root. Its edges
number the operations in store numbering (`value_order`): operations the structure cannot tell
apart are ordered by their REL/FUNC values instead of by the order the LLM wrote them.

During a question (`TreeReuse`), after query analysis, the question gets the tree with its
fingerprint, limited by the experiment:
- "own" (experiment 1): only the nodes on the question's own path;
- "other" (experiment 2): only the nodes at least one other question passed through (nodes that only the
  question itself created are hidden);
- "all": every node, its own path and other questions' paths.
At each node, the next step is chosen uniformly among the usable children (tool available, with a
store built with bindings the same REL/FUNC values as the question's, operations ready under the
question's own bindings), with a generator seeded by the question and the run. The step is forced:
the planner is not asked, and the sub-goal is written from a template (`forced_step`). When no
child is usable, or the node has none, the planner plans every remaining step. A question with no
match runs exactly as without a store.

A scored store (`score_store`, the node scoring experiment) is a store without bindings extended
with totals, so that a question can choose among usable children by score instead of uniformly.
A trajectory's key lists, per operation of the canonical query, its normalised REL/FUNC labels
(`label_key`). Each node keeps, per key, the visits N, the sum R of the visits' resolution scores
(the fraction of the step's outputs that the verifier resolved and no later step changed; 0 when
the verifier's reply had no output values), the sum E of the trajectories' final-answer
correctness (offline scorer), and the trajectories that ended there. The choice modes:
- "uniform": as above;
- "scheme1": the highest score_q(n) = ALPHA * own + (1 - ALPHA) * traj, every weight 1;
- "scheme2": the same, with each key weighted by the Jaccard similarity of its (operation, label)
  pairs to the question's: over the node's operations for own, over the whole key for traj.
own = (sum w R + a p) / (sum w N + a) and traj = (sum w E + a p) / (sum w N + a), with the
question's own baseline visit left out (leave-one-out). Ties are broken by the seeded generator.

Backtracking (the backtracking experiment, `TreeReuse(..., backtrack=True)`): a forced step fails
when its tool returned an error or no result (`tool_error`), when the verifier's reply had no
output values, or when the verifier bound none of the step's outputs; a node reached with children
but none usable is the fourth trigger. At the start of the next step the walk goes to the parent
of the current node (the failed node, or the node with no usable child) and takes the best untried
usable child there under the run's choice rule; if there is none it goes one level up, and so on.
"Tried" means chosen earlier at that node in this question. Only the position in the stored tree
moves: the question's bound values, memory and runtime tree stay as they are. The forced steps on
the branch left behind are marked abandoned. With no alternative anywhere up to the root, the walk
does what it does without backtracking: after a failure it continues from the failed node, and a
node with no usable child ends reuse (end reason "backtrack exhausted"). Until the first switch to
an alternative, the walk makes the same choices as without backtracking.
"""

import hashlib
import json
import random
import re
from dataclasses import dataclass
from itertools import groupby
from typing import Any, Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from agentflow.models.ir.canonical import (
    _fact_key,
    _structural_colors,
    canonical_query_dict,
    canonicalize_graph,
    ir_fingerprint,
)
from agentflow.models.ir.runtime import AbstractionTree, QueryAbstraction, build_goal_abstraction, describe_output
from agentflow.models.ir.structure import inputs, references
from agentflow.models.ir.validation import implied_types
from agentflow.models.ir.vocabulary import (
    FACT_FIELDS,
    FACTS,
    OPERATION_FIELDS,
    OPERATOR_TYPES,
    VAR,
    Operation,
    variable_type_of,
)

ROOT = "root"
# Which nodes a question may follow: its own path (experiment 1), other questions' paths
# (experiment 2), or both ("all").
EXPERIMENTS = ("own", "other", "all")

# How planner.normalize_tool_name records a tool it did not recognise.
UNMATCHED_TOOL = "No matched tool given"

# Why a question stops following the tree.
END_OF_TREE = "end of tree"
NOT_READY = "operations not ready"
TOOL_UNAVAILABLE = "tool unavailable"
BINDINGS_DIFFER = "bindings differ"
# With backtracking: a node with no usable child and no untried usable child anywhere up to the root.
BACKTRACK_EXHAUSTED = "backtrack exhausted"

# What triggers a backtrack: three ways a forced step fails, and a node with no usable child.
TOOL_ERROR = "tool error"
VERIFIER_NO_VALUES = "verifier reply without output values"
NOTHING_BOUND = "no requested output bound"
NO_USABLE_CHILD = "no usable child"
TRIGGERS = (TOOL_ERROR, VERIFIER_NO_VALUES, NOTHING_BOUND, NO_USABLE_CHILD)

# How the executor and the tools report a failed call (executor.execute_tool_command, the Python
# tool, solver.py when the tool was not found). A tool's own text that mentions an error is not one.
TOOL_ERROR_PREFIXES = ("Execution timed out after", "No execution captured from block")

# How a question chooses among the usable children of a node: uniformly, or by the highest score
# with every weight 1 (scheme 1) or with label-similarity weights (scheme 2).
CHOICES = ("uniform", "scheme1", "scheme2")
SCHEMES = ("scheme1", "scheme2")
# score = ALPHA * own + (1 - ALPHA) * traj. Both are averages with a prior of PRIOR_WEIGHT visits
# worth PRIOR each; a key with no label in common with the question's still weighs EPSILON.
ALPHA = 0.5
EPSILON = 0.001
PRIOR_WEIGHT = 1.0
PRIOR = 0.5
# Scores closer than this are tied; the seeded generator breaks the tie.
TIE = 1e-9


def question_id(task: str, index: int) -> str:
    return f"{task}/{index}"


def edge_key(op_refs: Sequence[int], tool: str, values: Optional[Sequence[str]] = None) -> str:
    """A step's identity: the covered query operations (as a set) and the tool, and in a store built
    with bindings the REL/FUNC values of those operations."""
    key: Dict[str, Any] = {"op_refs": sorted(set(op_refs)), "tool": tool}
    if values is not None:
        key["values"] = list(values)
    return json.dumps(key, sort_keys=True, separators=(",", ":"))


def node_id(parent: str, key: str) -> str:
    return hashlib.sha256(f"{parent}|{key}".encode("utf-8")).hexdigest()[:12]


def normalize_value(value: Any) -> str:
    """A REL/FUNC value as edges compare it: upper case, each run of spaces and hyphens one underscore."""
    return re.sub(r"[\s\-]+", "_", str(value).strip()).upper()


@dataclass
class ValueOrder:
    """A question's operations in store numbering, where operations the structure cannot tell apart
    are ordered by their REL/FUNC values (then by the question's own order). `to_store[i]` is the
    store number of the question's operation i, `to_own[s]` the question's number of store
    operation s, and `values[i]` the REL/FUNC values of the question's operation i, in slot order."""

    to_store: List[int]
    to_own: List[int]
    values: List[List[str]]
    changed: bool = False  # the store numbering differs from the question's own
    fingerprint_ok: bool = True  # False: re-ordering changed the canonical query; the own numbering is kept

    def store_refs(self, op_refs: Sequence[int]) -> List[int]:
        return sorted({self.to_store[i] for i in op_refs})

    def own_refs(self, store_refs: Sequence[int]) -> List[int]:
        return sorted({self.to_own[s] for s in store_refs})

    def edge_values(self, store_refs: Sequence[int]) -> List[str]:
        """The REL/FUNC values of a step covering `store_refs`, in slot order."""
        return [v for s in sorted(set(store_refs)) for v in self.values[self.to_own[s]]]

    def to_dict(self) -> Dict[str, Any]:
        return {"changed": self.changed, "fingerprint_ok": self.fingerprint_ok}


def _operation_values(op: dict, bindings: Dict[str, Any], types: Dict[str, Any], color: Dict[str, int]) -> List[str]:
    """The REL/FUNC values of one canonical operation in slot order: a COMPUTE's function; a RESOLVE's
    predicates in canonical fact order, facts the structure cannot tell apart ordered by value."""
    def value(var: str) -> str:
        return normalize_value(bindings.get(var, ""))

    values: List[str] = []
    for name, kind, _ in OPERATION_FIELDS[op["operation"]]:
        if kind == VAR and types.get(op[name]) in OPERATOR_TYPES:
            values.append(value(op[name]))
        elif kind == FACTS:
            # Canonical facts are sorted by key, so facts with equal keys are adjacent.
            for _, facts in groupby(op[name], key=lambda fact: _fact_key(fact, color, op["output"])):
                per_fact = sorted([value(fact[f]) for f, fkind, _ in FACT_FIELDS
                                   if fkind == VAR and types.get(fact[f]) in OPERATOR_TYPES] for fact in facts)
                values += [v for fact_values in per_fact for v in fact_values]
    return values


def value_order(abstract_query: Dict[str, Any], initial_bindings: Dict[str, Any],
                normalized_tools: Any, fingerprint: Optional[str]) -> ValueOrder:
    """The store numbering of a valid canonical query: the canonical order, with ties between
    operations broken by their REL/FUNC values before the question's own order. If the re-ordered
    query no longer has the same fingerprint (a tie that was not a true symmetry), the question's
    own numbering is kept."""
    operations, targets = abstract_query["operations"], abstract_query["targets"]
    types = implied_types([v for op in operations for v in references(op)] + list(targets))
    color = _structural_colors(types, operations, set(targets))
    values = [_operation_values(op, initial_bindings, types, color) for op in operations]
    graph = canonicalize_graph(types, operations, targets, tie_keys=[json.dumps(v) for v in values])
    identity = list(range(len(operations)))
    changed = graph.order != identity
    reordered = {"abstract_query": canonical_query_dict(graph), "normalized_tools": normalized_tools}
    if ir_fingerprint(reordered) != fingerprint:
        return ValueOrder(identity, identity, values, changed=changed, fingerprint_ok=False)
    to_store = [0] * len(operations)
    for store, own in enumerate(graph.order):
        to_store[own] = store
    return ValueOrder(to_store, list(graph.order), values, changed=changed)


def query_value_order(query: Dict[str, Any]) -> ValueOrder:
    """`value_order` of a valid query abstraction as saved in an output JSON."""
    return value_order(query["abstract_query"], query.get("initial_bindings") or {},
                       query.get("normalized_tools"), query.get("fingerprint"))


def recognised_tool(tool: Any) -> bool:
    """Whether a step's recorded tool is one the planner recognised. An unrecognised tool is recorded
    as no name, or as planner.normalize_tool_name's "No matched tool given: ..."; such a step ran
    no tool."""
    return isinstance(tool, str) and bool(tool) and not tool.startswith(UNMATCHED_TOOL)


def path_from_output(output: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], str, List[int]]:
    """The path a solved question took, from its output JSON: one step per node of its abstraction
    tree, in step order, each with the step's op_refs, tool (as recorded in the run), canonical
    abstract goal and step number. A step whose tool was not recognised is left out and the next
    step attaches to the one before it (skip-and-connect): no tool ran and no result came back. The
    verifier may still have given values for that step's operations; a stored step is used at run
    time only if its operations are ready under the current question's values. The path ends at the
    first step without a node: the tree froze there, or the solve ended. In a run with backtracking,
    the forced steps a backtrack abandoned are left out too. Returns (path, how it ended, the skipped
    steps)."""
    query = output.get("query_abstraction") or {}
    if not query.get("valid"):
        return [], "query invalid", []
    tree = output.get("abstraction_tree") or {}
    nodes = tree.get("nodes") or {}
    actions = output.get("memory") or {}
    # Steps a backtrack abandoned are not on the path the question ended up taking.
    abandoned = {s["step"] for s in (output.get("tree_reuse") or {}).get("steps") or []
                 if s.get("abandoned_by") is not None}
    path: List[Dict[str, Any]] = []
    skipped: List[int] = []
    step = 1
    while True:
        node = nodes.get(str(step), nodes.get(step))
        if node is None:
            if tree.get("frozen_at") == step:
                return path, f"tree frozen at step {step}", skipped
            return path, "solve ended", skipped
        tool = (actions.get(f"Action Step {step}") or {}).get("tool_name")
        if step in abandoned:
            pass
        elif recognised_tool(tool):
            path.append({"op_refs": list(node["op_refs"]), "tool": tool, "abstract_goal": node.get("serialized"),
                         "step": step})
        else:
            skipped.append(step)
        step += 1


def _new_node(id_: str, parent: Optional[str], depth: int, step: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    node = {"id": id_, "parent": parent, "depth": depth, "sources": [], "ended": [], "children": []}
    if step is not None:
        node.update(op_refs=sorted(set(step["op_refs"])), tool=step["tool"], abstract_goal=step["abstract_goal"])
        if "values" in step:
            node["values"] = step["values"]
    return node


def _add_path(trees: Dict[str, Dict[str, Any]], query: Dict[str, Any], question: str, path: List[Dict[str, Any]]) -> None:
    tree = trees.setdefault(query["fingerprint"], {
        "fingerprint": query["fingerprint"],
        "abstract_query": query.get("abstract_query"),
        "normalized_tools": query.get("normalized_tools"),
        "nodes": {ROOT: _new_node(ROOT, None, 0)},
    })
    nodes = tree["nodes"]
    parent = ROOT
    nodes[ROOT]["sources"].append(question)
    for step in path:
        nid = node_id(parent, edge_key(step["op_refs"], step["tool"], step.get("values")))
        if nid not in nodes:
            nodes[nid] = _new_node(nid, parent, nodes[parent]["depth"] + 1, step)
            nodes[parent]["children"].append(nid)
        nodes[nid]["sources"].append(question)
        parent = nid
    nodes[parent]["ended"].append(question)


def _store_path(path: List[Dict[str, Any]], order: ValueOrder) -> List[Dict[str, Any]]:
    """A path in store numbering, each step with the REL/FUNC values of its operations."""
    steps = []
    for step in path:
        refs = order.store_refs(step["op_refs"])
        steps.append({**step, "op_refs": refs, "values": order.edge_values(refs)})
    return steps


def first_steps(tree: Dict[str, Any], order: Optional[ValueOrder]) -> List[Dict[str, Any]]:
    """The root's children a question could take first: all of them, or in a store built with
    bindings those whose values equal the question's (`order`). Tools and readiness are not checked."""
    nodes = tree["nodes"]
    children = [nodes[c] for c in nodes[ROOT]["children"]]
    if order is None:
        return children
    return [c for c in children if order.edge_values(c["op_refs"]) == c["values"]]


def build_store(baseline_label: str,
                outputs: Iterable[Tuple[str, int, Optional[Dict[str, Any]], Optional[bool]]],
                bindings: bool = False) -> Dict[str, Any]:
    """The merged store, from the baseline's (task, index, output JSON or None, correct or None).
    Every question is listed with whether it is eligible and, if not, why. `others_sharing` counts
    the other eligible questions with the same fingerprint. `predicted_hit` says whether the
    question (any with a valid query) could take a first step in experiment "other" and "all"
    (tools and readiness not checked). With `bindings`, edges keep the REL/FUNC values of their
    operations in store numbering, and each question records its `value_order`."""
    questions: Dict[str, Dict[str, Any]] = {}
    trees: Dict[str, Dict[str, Any]] = {}
    orders: Dict[str, ValueOrder] = {}
    for task, index, output, correct in outputs:
        qid = question_id(task, index)
        if output is None:
            questions[qid] = {"task": task, "index": index, "eligible": False, "reason": "no output file",
                              "fingerprint": None, "correct": correct}
            continue
        query = output.get("query_abstraction") or {}
        path, path_end, skipped = path_from_output(output)
        if path_end == "query invalid":
            reason = path_end
        elif not path:
            reason = "no step with a recognised tool" if skipped else f"no node ({path_end})"
        else:
            reason = None if correct is not None else "not scored"
        questions[qid] = {
            "task": task, "index": index, "pid": output.get("pid"), "correct": correct,
            "fingerprint": query.get("fingerprint") if query.get("valid") else None,
            "eligible": reason is None, "reason": reason, "path_length": len(path), "path_end": path_end,
            "skipped_steps": skipped,
        }
        if bindings and query.get("valid"):
            orders[qid] = query_value_order(query)
            questions[qid]["value_order"] = orders[qid].to_dict()
        if reason is None:
            _add_path(trees, query, qid, _store_path(path, orders[qid]) if bindings else path)
    for qid, entry in questions.items():
        tree = trees.get(entry["fingerprint"]) if entry["fingerprint"] else None
        entry["others_sharing"] = sum(1 for s in tree["nodes"][ROOT]["sources"] if s != qid) if tree else 0
        first = first_steps(tree, orders.get(qid)) if tree else []
        entry["predicted_hit"] = {"other": any(s != qid for c in first for s in c["sources"]), "all": bool(first)}
    return {"baseline_label": baseline_label, "bindings": bindings, "questions": questions, "trees": trees}


def label_key(abstract_query: Dict[str, Any], initial_bindings: Dict[str, Any]) -> List[List[str]]:
    """A trajectory's key: for each operation of the canonical query, in canonical order, the sorted
    normalised REL/FUNC labels it names (a COMPUTE's function, a RESOLVE's predicates). Labels are
    bound by query analysis and never change, so a question has one key for the whole solve."""
    return [sorted({normalize_value(initial_bindings[v]) for v in references(op)
                    if variable_type_of(v) in OPERATOR_TYPES and str(initial_bindings.get(v) or "").strip()})
            for op in abstract_query["operations"]]


def key_text(key: Sequence[Sequence[str]]) -> str:
    """A key as the rows of a scored store name it."""
    return json.dumps([list(labels) for labels in key], ensure_ascii=False, separators=(",", ":"))


def label_pairs(key: Sequence[Sequence[str]], op_refs: Optional[Iterable[int]] = None) -> FrozenSet[Tuple[int, str]]:
    """The (operation, label) pairs of a key, or only those of the operations `op_refs`."""
    ops = None if op_refs is None else set(op_refs)
    return frozenset((i, label) for i, labels in enumerate(key) if ops is None or i in ops for label in labels)


def jaccard(x: FrozenSet, y: FrozenSet) -> float:
    """|x and y| / |x or y|; 1 when both are empty (nothing tells them apart)."""
    return len(x & y) / len(x | y) if x or y else 1.0


def similarity_weight(x: FrozenSet, y: FrozenSet) -> float:
    return EPSILON + (1 - EPSILON) * jaccard(x, y)


def verifier_failed(response: str) -> bool:
    """Whether a recorded verifier reply has no list of output values: str() of the parsed reply
    without one, or the raw text of a reply that could not be parsed (cut off at the output limit)."""
    if response.startswith("analysis="):
        at = response.rfind(" output_values=")
        return at < 0 or not response[at + len(" output_values="):].startswith("[")
    try:
        parsed = json.loads(response)
    except ValueError:
        return True
    return not (isinstance(parsed, dict) and isinstance(parsed.get("output_values"), list))


def _block_error(result: Any) -> Optional[str]:
    """Why one executed block's result is a failure, or None: the Python tool's {"error": ...}, the
    executor's time-out, a block that set no result, or an empty result."""
    if isinstance(result, dict) and "error" in result:
        return f"error: {result['error']}"
    if isinstance(result, str):
        if not result.strip():
            return "empty result"
        if result.startswith(TOOL_ERROR_PREFIXES):
            return result
    if result is None:
        return "no result"
    return None


def tool_error(result: Any) -> Optional[str]:
    """Why a step's tool call failed, or None when at least one executed block returned a usable
    result. execute_tool_command returns a list with one result per executed block; a string in
    place of that list is an error from the executor ("Error in execute_tool_command: ...") or from
    solver.py ("No result was generated because the tool was not found."). An empty list means no
    block of the command ran."""
    if result is None:
        return "no tool result"
    if isinstance(result, str):
        return result[:300] if result.strip() else "no tool result"
    if isinstance(result, list):
        if not result:
            return "no tool result: no block of the command ran"
        errors = [_block_error(r) for r in result]
        return "; ".join(errors)[:300] if all(errors) else None
    return _block_error(result)


def step_failure(result: Any, raw_output_values: Any, requested: Sequence[str],
                 bound: Dict[str, str]) -> Optional[Tuple[str, str]]:
    """(trigger, detail) when a forced step failed, checked in this order: its tool call failed
    (`tool_error`), the verifier's reply had no list of output values, or the verifier bound none of
    the requested outputs. None when the step bound at least one output (partial resolution is not
    a failure) or had none to bind."""
    error = tool_error(result)
    if error:
        return TOOL_ERROR, error
    if not isinstance(raw_output_values, list):
        return VERIFIER_NO_VALUES, "the verifier's reply has no list of output values"
    if requested and not bound:
        return NOTHING_BOUND, f"none of {', '.join(requested)} bound"
    return None


def step_triggers(output: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The backtracking triggers of a solved question, from its output JSON, in step order: the
    failures of its forced steps (the same rules as `step_failure`, from the recorded tool result,
    verifier reply and resolved outputs), and the nodes reached with no usable child. A run with
    backtracking records the latter in its `backtracks`; a run without it ends reuse there, with
    end reason "operations not ready", "tool unavailable" or "bindings differ". Works on runs with
    and without backtracking, so that runs without it (the controls) show where a trigger occurs."""
    record = output.get("tree_reuse") or {}
    nodes = (output.get("abstraction_tree") or {}).get("nodes") or {}
    actions = output.get("memory") or {}
    found: List[Dict[str, Any]] = []
    for entry in record.get("steps") or []:
        if entry.get("how") != "forced":
            continue
        step = entry["step"]
        result = output.get(f"tool_result_{step}", (actions.get(f"Action Step {step}") or {}).get("result"))
        response = output.get(f"verifier_{step}_response")
        node = nodes.get(str(step), nodes.get(step)) or {}
        requested = list(node.get("outputs") or [])
        raw = [] if not isinstance(response, str) or not verifier_failed(response) else None
        failure = step_failure(result, raw, requested, node.get("resolved") or {})
        if failure:
            found.append({"step": step, "trigger": failure[0], "detail": failure[1], "node": entry.get("node")})
    if record.get("backtrack"):
        for entry in record.get("backtracks") or []:
            if entry["trigger"] == NO_USABLE_CHILD:
                found.append({"step": entry["step"], "trigger": NO_USABLE_CHILD, "detail": entry.get("detail", ""),
                              "node": entry.get("from")})
    else:
        end = record.get("end") or {}
        if end.get("reason") in (NOT_READY, TOOL_UNAVAILABLE, BINDINGS_DIFFER):
            before = [e for e in record.get("steps") or [] if e.get("how") == "forced" and e["step"] < end["step"]]
            found.append({"step": end["step"], "trigger": NO_USABLE_CHILD,
                          "detail": f"{end['reason']}: {end.get('detail', '')}",
                          "node": before[-1].get("node") if before else ROOT})
    return sorted(found, key=lambda t: (t["step"], t["trigger"] == NO_USABLE_CHILD))


def step_resolution(output: Dict[str, Any], step: int) -> Tuple[float, bool]:
    """(resolution score, verifier failed) of one step of a solved question: the fraction of the
    step's outputs that the verifier resolved and no later step resolved to another value. When the
    verifier's reply had no output values the score is 0 and the failure is flagged."""
    nodes = (output.get("abstraction_tree") or {}).get("nodes") or {}
    response = output.get(f"verifier_{step}_response")
    if isinstance(response, str) and verifier_failed(response):
        return 0.0, True
    node = nodes.get(str(step), nodes.get(step)) or {}
    outputs = node.get("outputs") or []
    if not outputs:
        return 0.0, False
    resolved = node.get("resolved") or {}
    later = [n.get("resolved") or {} for k, n in nodes.items() if int(k) > step]
    kept = [v for v in outputs if v in resolved and all(r.get(v, resolved[v]) == resolved[v] for r in later)]
    return len(kept) / len(outputs), False


def score_store(store: Dict[str, Any],
                outputs: Iterable[Tuple[str, int, Optional[Dict[str, Any]], Optional[bool]]]) -> Dict[str, Any]:
    """The store extended for the scored choice modes, from the baseline outputs it was built from
    and each question's offline correctness: (task, index, output JSON or None, correct or None).
    Every eligible question gets its key and offline correctness e. Every node on its path gets a
    visit in the row of that key: N + 1, R + the step's resolution score, E + e, and end + 1 where
    the path ended. Each node also keeps its visitors' resolution scores (for leave-one-out) and
    the visitors whose verifier reply had no output values. The trees are not changed: a run with
    the scored store follows the same nodes as one with the store. Raises ValueError if a path is
    not in the store (it was built from other outputs) or the store was built with bindings."""
    if store.get("bindings"):
        raise ValueError("a store built with bindings cannot be scored")
    store = json.loads(json.dumps(store))
    questions, trees = store["questions"], store["trees"]
    visits = failures = 0
    for task, index, output, correct in outputs:
        qid = question_id(task, index)
        entry = questions.get(qid)
        if not entry or not entry["eligible"]:
            continue
        if output is None or correct is None:
            raise ValueError(f"{qid} is eligible but has no output or no offline score")
        query = output["query_abstraction"]
        key = label_key(query["abstract_query"], query.get("initial_bindings") or {})
        entry["key"], entry["offline_correct"] = key, bool(correct)
        nodes = trees[entry["fingerprint"]]["nodes"]
        path = path_from_output(output)[0]
        parent = ROOT
        for step in path:
            nid = node_id(parent, edge_key(step["op_refs"], step["tool"]))
            if nid not in nodes or qid not in nodes[nid]["sources"]:
                raise ValueError(f"{qid}: step {step['step']} is not in the store; was it built from other outputs?")
            node = nodes[nid]
            r, failed = step_resolution(output, step["step"])
            row = node.setdefault("rows", {}).setdefault(key_text(key), {"N": 0, "R": 0.0, "E": 0, "end": 0})
            row["N"] += 1
            row["R"] += r
            row["E"] += int(bool(correct))
            node.setdefault("resolution", {})[qid] = r
            if failed:
                node.setdefault("verifier_failed", []).append(qid)
                failures += 1
            visits += 1
            parent = nid
        if parent != ROOT:
            nodes[parent]["rows"][key_text(key)]["end"] += 1
    # A store built before bindings existed has no "bindings" entry.
    head = {"baseline_label": store["baseline_label"], "bindings": bool(store.get("bindings"))}
    scoring = {"correct": "offline scorer (test/run_stats/offline_score.py)", "visits": visits,
               "verifier_failures": failures}
    return {**head, "scoring": scoring, **{k: v for k, v in store.items() if k not in head}}


def comparison_set(store: Dict[str, Any]) -> List[str]:
    """Q*: the eligible questions whose baseline path passes a node (the root included) with two or
    more children, where a scored choice could differ from a uniform one. Fixed by the store alone,
    so it is the same for every run."""
    chosen = set()
    for tree in store["trees"].values():
        for node in tree["nodes"].values():
            if len(node["children"]) >= 2:
                chosen.update(node["sources"])
    return sorted(q for q in chosen if store["questions"].get(q, {}).get("eligible"))


class TreeStore:
    """The merged store one run reads; it is never written."""

    def __init__(self, path: str) -> None:
        self.path = path
        with open(path) as f:
            data = json.load(f)
        self.baseline_label: Optional[str] = data.get("baseline_label")
        self.questions: Dict[str, Dict[str, Any]] = data["questions"]
        self.trees: Dict[str, Dict[str, Any]] = data["trees"]
        # Built with bindings: edges keep REL/FUNC values and number operations in store numbering.
        self.bindings: bool = bool(data.get("bindings"))
        # Extended by score_store: per-key totals on every node, for the scored choice modes.
        self.scored: bool = "scoring" in data

    def tree(self, fingerprint: Optional[str]) -> Optional[Dict[str, Any]]:
        return self.trees.get(fingerprint) if fingerprint else None

    def correct(self, question: str) -> bool:
        return bool((self.questions.get(question) or {}).get("correct"))


def forced_step(node: Dict[str, Any], tree: AbstractionTree) -> Dict[str, str]:
    """The sub-goal and context of a forced step, written from the node's operations and the
    current question's bindings: "Compute"/"Find" and what each output stands for, and the known
    values of the step's inputs. The same template serves every experiment."""
    env = tree.env
    operations = [env.operations[i] for i in node["op_refs"]]
    outputs = [op["output"] for op in operations]
    parts = [("Find " if op["operation"] == Operation.RESOLVE.value else "Compute ")
             + describe_output(op, env.values, outputs) for op in operations]
    known = sorted({v for op in operations for v in inputs(op) if v in env.values and v not in outputs})
    known_text = "; ".join(f"{v} = {json.dumps(env.values[v], ensure_ascii=False)}" for v in known) or "none"
    return {"sub_goal": ". Then ".join(parts) + ".", "context": f"Known values: {known_text}."}


class TreeReuse:
    """Reuse of the merged store for one question, in experiment "own", "other" or "all", choosing
    among usable children uniformly or by score (`CHOICES`; the scored modes need a scored store),
    optionally with backtracking (see the module docstring)."""

    def __init__(self, store: TreeStore, question: str, experiment: str, run: int,
                 rng: Optional[random.Random] = None, choice: str = "uniform", backtrack: bool = False) -> None:
        if experiment not in EXPERIMENTS:
            raise ValueError(f"experiment must be one of {EXPERIMENTS}, not {experiment!r}")
        if choice not in CHOICES:
            raise ValueError(f"choice must be one of {CHOICES}, not {choice!r}")
        if choice != "uniform" and not store.scored:
            raise ValueError(f"choice {choice} needs a scored store (tree_reuse/score_store.py), not {store.path}")
        self.store = store
        self.question = question
        self.experiment = experiment
        self.run = run
        self.choice = choice
        # With a scored store: the question's key and its (operation, label) pairs, and the weights
        # of the stored keys, fixed for the whole walk.
        self.key: Optional[List[List[str]]] = None
        self.pairs: Optional[FrozenSet[Tuple[int, str]]] = None
        self._traj_weights: Dict[str, float] = {}
        self._own_weights: Dict[Tuple[str, Tuple[int, ...]], float] = {}
        self.last_choice: Optional[Dict[str, Any]] = None
        # A str seed gives the same sequence in every process (it does not depend on hash randomization).
        self.rng = rng or random.Random(f"{question}#run{run}")
        self.fingerprint: Optional[str] = None
        self.tree: Optional[Dict[str, Any]] = None
        self.others_sharing = 0
        self.own_in_store = False
        # With a store built with bindings: the question's operations in store numbering.
        self.order: Optional[ValueOrder] = None
        self.current = ROOT
        self.following = False
        self.options: Dict[str, int] = {}
        self.end: Optional[Dict[str, Any]] = None
        self.steps: List[Dict[str, Any]] = []
        # Backtracking: the children chosen so far at each node, the forced steps on the current
        # path as (step, node id), a failure of the latest forced step waiting for the next step,
        # and one entry per trigger.
        self.backtrack = backtrack
        self.tried: Dict[str, set] = {}
        self.path: List[Tuple[int, str]] = []
        self.failure: Optional[Dict[str, Any]] = None
        self.backtracks: List[Dict[str, Any]] = []
        self.last_backtrack: Optional[int] = None

    def _allowed(self, node: Dict[str, Any]) -> bool:
        if self.experiment == "own":
            return self.question in node["sources"]
        if self.experiment == "other":
            return any(s != self.question for s in node["sources"])
        return True

    def _children(self, node: str) -> List[Dict[str, Any]]:
        nodes = self.tree["nodes"]
        return sorted((nodes[c] for c in nodes[node]["children"] if self._allowed(nodes[c])), key=lambda n: n["id"])

    def start(self, query: QueryAbstraction) -> None:
        """Look up the tree with the question's fingerprint; it matches if the experiment leaves at
        least one first step to follow."""
        self.fingerprint = query.fingerprint if query.valid else None
        if self.store.scored and query.valid:
            self.key = label_key(query.abstract_query, query.initial_bindings)
            self.pairs = label_pairs(self.key)
        if self.store.bindings and query.valid:
            self.order = value_order(query.abstract_query, query.initial_bindings, query.normalized_tools,
                                     query.fingerprint)
        tree = self.store.tree(self.fingerprint)
        if tree is not None:
            sources = tree["nodes"][ROOT]["sources"]
            self.others_sharing = sum(1 for s in sources if s != self.question)
            self.own_in_store = self.question in sources
            self.tree = tree
            if self._children(ROOT):
                self.following = True
            else:
                self.tree = None
        self._log("lookup", {"query_valid": query.valid, "found": self.following,
                             "others_sharing": self.others_sharing, "own_in_store": self.own_in_store,
                             "value_order": self.order.to_dict() if self.order else None, "key": self.key})

    def next_node(self, tree: AbstractionTree, available_tools: Sequence[str], step: int) -> Optional[Dict[str, Any]]:
        """The next node, chosen among the usable children of the current node (`_choose`); None
        when the question follows no tree (any more), in which case reuse ends here. A child is
        usable when its tool is available, its REL/FUNC values (store built with bindings) equal
        the question's, and the goal check passes on the current bindings (the same check a
        planner's goal gets, run without changing the tree). With bindings, the returned node's
        op_refs are in the question's own numbering (store_op_refs keeps the store's).

        With backtracking, a failure of the latest forced step (`failed`) or a node with children
        but none usable first sends the walk back (`_backtrack`). Without an alternative, a failed
        step's node is followed as without backtracking, and a node with no usable child ends reuse
        with reason "backtrack exhausted"."""
        if not self.following:
            return None
        self.last_backtrack = None
        if self.failure is not None:
            failure, self.failure = self.failure, None
            node = self._backtrack(tree, available_tools, step, failure["trigger"], failure["detail"])
            if node is not None:
                return self._for_question(node)
        children = self._children(self.current)
        if not children:
            return self._stop(step, END_OF_TREE)
        if self.backtrack:
            tried = self.tried.get(self.current, set())
            children = [c for c in children if c["id"] not in tried]
        usable, reasons = [], {}
        for child in children:
            reason = self._unusable(child, tree, available_tools)
            if reason:
                reasons[child["id"]] = reason
            else:
                usable.append(child)
        self.options = {"children": len(children), "usable": len(usable)}
        if not usable:
            if all(r.startswith(BINDINGS_DIFFER) for r in reasons.values()):
                kind = BINDINGS_DIFFER
            elif any(r.startswith(NOT_READY) for r in reasons.values()):
                kind = NOT_READY
            else:
                kind = TOOL_UNAVAILABLE
            detail = "; ".join(f"{c}: {r}" for c, r in reasons.items())
            if not self.backtrack:
                return self._stop(step, kind, detail)
            node = self._backtrack(tree, available_tools, step, NO_USABLE_CHILD, f"{kind}: {detail}")
            if node is None:
                return self._stop(step, BACKTRACK_EXHAUSTED, detail, cause=kind)
            return self._for_question(node)
        return self._for_question(self._choose(children, usable))

    def _for_question(self, node: Dict[str, Any]) -> Dict[str, Any]:
        """The node as the question uses it: with bindings, its op_refs in the question's numbering."""
        if self.order is None:
            return node
        return {**node, "op_refs": self._own_refs(node), "store_op_refs": node["op_refs"]}

    def _backtrack(self, tree: AbstractionTree, available_tools: Sequence[str], step: int,
                   trigger: str, detail: str) -> Optional[Dict[str, Any]]:
        """The alternative after a trigger at the current node: starting at its parent and going up
        to the root, the first node with an untried usable child gives the next node, chosen among
        its untried usable children by the run's choice rule. The forced steps below that node are
        marked abandoned. Every trigger is recorded in `backtracks`, with or without an alternative;
        None when there is none (nothing else changes then)."""
        nodes = self.tree["nodes"]
        entry: Dict[str, Any] = {"index": len(self.backtracks), "step": step, "trigger": trigger,
                                 "detail": detail, "from": self.current}
        ancestor, levels = nodes[self.current]["parent"], 1
        while ancestor is not None:
            children = self._children(ancestor)
            tried = self.tried.get(ancestor, set())
            untried = [c for c in children if c["id"] not in tried]
            usable = [c for c in untried if self._unusable(c, tree, available_tools) is None]
            if usable:
                node = self._choose(children, usable)
                depth = nodes[ancestor]["depth"]
                abandoned = [s for s, n in self.path if nodes[n]["depth"] > depth]
                self.path = [(s, n) for s, n in self.path if nodes[n]["depth"] <= depth]
                for record in self.steps:
                    if record["how"] == "forced" and record["step"] in abandoned:
                        record["abandoned_by"] = entry["index"]
                self.options = {"children": len(children), "usable": len(usable), "untried": len(untried)}
                entry.update(action="switched", to=ancestor, levels=levels, abandoned=abandoned,
                             chosen=node["id"], candidates=[c["id"] for c in usable])
                self.backtracks.append(entry)
                self.last_backtrack = entry["index"]
                self._log("backtrack", entry)
                return node
            ancestor, levels = nodes[ancestor]["parent"], levels + 1
        entry.update(action="left tree" if trigger == NO_USABLE_CHILD else "continued", to=None, levels=None,
                     abandoned=[], chosen=None, candidates=[])
        self.backtracks.append(entry)
        self._log("backtrack", entry)
        return None

    def failed(self, step: int, trigger: str, detail: str) -> None:
        """With backtracking: the forced step `step` failed (`step_failure`), so the next step starts
        with a backtrack. Without backtracking nothing is recorded, and the walk goes on as before."""
        if not self.backtrack:
            return
        record = next((s for s in reversed(self.steps) if s["step"] == step), None)
        if record is None or record["how"] != "forced":
            return
        record["failure"] = {"trigger": trigger, "detail": detail}
        self._log("failure", {"step": step, "node": record["node"], "trigger": trigger, "detail": detail})
        if self.following:
            self.failure = {"step": step, "trigger": trigger, "detail": detail}

    def _choose(self, children: List[Dict[str, Any]], usable: List[Dict[str, Any]]) -> Dict[str, Any]:
        """A usable child: uniformly, or the highest score under the run's scheme, ties broken by the
        seeded generator. With a scored store every candidate's scores under both schemes are kept
        in `last_choice`, with the chosen child and the question's own baseline child."""
        scores = {c["id"]: {scheme: self.node_score(c, scheme) for scheme in SCHEMES}
                  for c in usable} if self.pairs is not None else {}
        tied = usable
        if self.choice != "uniform":
            best = max(scores[c["id"]][self.choice]["score"] for c in usable)
            tied = [c for c in usable if scores[c["id"]][self.choice]["score"] >= best - TIE]
        node = tied[self.rng.randrange(len(tied))]
        self.last_choice = {
            "mode": self.choice,
            "chosen": node["id"],
            "own_child": next((c["id"] for c in children if self.question in c["sources"]), None),
            "tied": len(tied) if self.choice != "uniform" else None,
            "candidates": [{"node": c["id"], "own": self.question in c["sources"],
                            **({"scores": scores[c["id"]]} if scores else {})} for c in usable],
        }
        return node

    def node_score(self, node: Dict[str, Any], scheme: str) -> Dict[str, float]:
        """own, traj and score_q(n) of a child under scheme 1 (every weight 1) or scheme 2 (label
        weights), with the effective support sum w N of each. Leave-one-out: if the question's own
        baseline path passed through the node, its visit is taken out of the row of its baseline key."""
        entry = self.store.questions.get(self.question) or {}
        own_key = key_text(entry["key"]) if self.question in node["sources"] and "key" in entry else None
        own_n = own_r = traj_n = traj_e = 0.0
        for text, row in (node.get("rows") or {}).items():
            n, r, e = row["N"], row["R"], row["E"]
            if text == own_key:
                n, r, e = n - 1, r - node["resolution"][self.question], e - int(entry["offline_correct"])
            if n <= 0:
                continue
            if scheme == "scheme1":
                w_own = w_traj = 1.0
            else:
                w_own, w_traj = self._own_weight(text, node["op_refs"]), self._traj_weight(text)
            own_n += w_own * n
            own_r += w_own * r
            traj_n += w_traj * n
            traj_e += w_traj * e
        own = (own_r + PRIOR_WEIGHT * PRIOR) / (own_n + PRIOR_WEIGHT)
        traj = (traj_e + PRIOR_WEIGHT * PRIOR) / (traj_n + PRIOR_WEIGHT)
        return {"own": own, "traj": traj, "score": ALPHA * own + (1 - ALPHA) * traj,
                "support_own": own_n, "support_traj": traj_n}

    def _traj_weight(self, text: str) -> float:
        """Weight of a stored key for the trajectory score: similarity over the whole key."""
        if text not in self._traj_weights:
            self._traj_weights[text] = similarity_weight(label_pairs(json.loads(text)), self.pairs)
        return self._traj_weights[text]

    def _own_weight(self, text: str, op_refs: Sequence[int]) -> float:
        """Weight of a stored key for the node score: similarity over the node's operations only."""
        cache = (text, tuple(op_refs))
        if cache not in self._own_weights:
            self._own_weights[cache] = similarity_weight(label_pairs(json.loads(text), op_refs),
                                                         label_pairs(self.key, op_refs))
        return self._own_weights[cache]

    def _own_refs(self, node: Dict[str, Any]) -> List[int]:
        return self.order.own_refs(node["op_refs"]) if self.order is not None else node["op_refs"]

    def _unusable(self, node: Dict[str, Any], tree: AbstractionTree, available_tools: Sequence[str]) -> Optional[str]:
        if node["tool"] not in available_tools:
            return f"{TOOL_UNAVAILABLE}: {node['tool']}"
        if self.order is not None:
            values = self.order.edge_values(node["op_refs"])
            if values != node["values"]:
                return f"{BINDINGS_DIFFER}: stored {node['values']}, question {values}"
        if not tree.active:
            return f"{NOT_READY}: the question's tree is {tree.status}"
        goal = build_goal_abstraction({"op_refs": self._own_refs(node)}, tree.env)
        if not goal.valid:
            return f"{NOT_READY}: " + "; ".join(str(e) for e in goal.errors)
        return None

    def forced(self, step: int, node: Dict[str, Any]) -> None:
        others = [s for s in node["sources"] if s != self.question]
        record = {"step": step, "how": "forced", "node": node["id"], "depth": node["depth"], **self.options,
                  "own": self.question in node["sources"], "others": len(others),
                  "others_correct": sum(1 for s in others if self.store.correct(s))}
        if "values" in node:
            record["values"] = node["values"]
        if self.last_choice is not None:
            record["choice"], self.last_choice = self.last_choice, None
        if self.backtrack:
            record["backtrack"] = self.last_backtrack
            record["abandoned_by"] = None
            self.tried.setdefault(node["parent"], set()).add(node["id"])
            self.path.append((step, node["id"]))
        self.steps.append(record)
        self._log("forced", {**record, "op_refs": node["op_refs"], "store_op_refs": node.get("store_op_refs"),
                             "tool": node["tool"]})
        self.current = node["id"]

    def planned(self, step: int) -> None:
        self.steps.append({"step": step, "how": "planned"})

    def _stop(self, step: int, reason: str, detail: str = "", cause: Optional[str] = None) -> None:
        self.following = False
        self.end = {"step": step, "reason": reason, "detail": detail}
        if cause is not None:
            self.end["cause"] = cause
        self._log("end", self.end)
        return None

    def _log(self, event: str, record: Dict[str, Any]) -> None:
        print(f"[TREE-REUSE] {json.dumps({'question': self.question, 'experiment': self.experiment, 'choice': self.choice, 'run': self.run, 'event': event, **record}, ensure_ascii=False)}")

    def to_dict(self) -> Dict[str, Any]:
        """The record kept in the output JSON. state: "no match", "on tree" (at the end of the
        solve, the question was still following the tree), or "left tree" (see `end`).
        own_prefix: forced steps on the question's own C0 path before the first that is not, counted
        on the steps a backtrack did not abandon. With backtracking, `backtracks` lists every trigger
        (`_backtrack`), and each forced step says which backtrack chose it and which abandoned it."""
        forced = [s for s in self.steps if s["how"] == "forced"]
        kept = [s for s in forced if s.get("abandoned_by") is None]
        own_prefix = 0
        for s in kept:
            if not s["own"]:
                break
            own_prefix += 1
        return {
            "store": self.store.path,
            "baseline_label": self.store.baseline_label,
            "experiment": self.experiment,
            "bindings": self.store.bindings,
            "choice": self.choice,
            "scored_store": self.store.scored,
            "key": self.key,
            "run": self.run,
            "question": self.question,
            "fingerprint": self.fingerprint,
            "found": self.tree is not None,
            "others_sharing": self.others_sharing,
            "own_in_store": self.own_in_store,
            "value_order": self.order.to_dict() if self.order else None,
            "state": "no match" if self.tree is None else ("on tree" if self.following else "left tree"),
            "end": self.end,
            "forced_steps": len(forced),
            "reached_end": bool(forced) and not self._children(self.current),
            "own_prefix": own_prefix,
            "left_own_path_at": next((s["step"] for s in kept if not s["own"]), None),
            "steps": self.steps,
            "backtrack": self.backtrack,
            "backtracks": self.backtracks,
            "abandoned_steps": len(forced) - len(kept),
        }
