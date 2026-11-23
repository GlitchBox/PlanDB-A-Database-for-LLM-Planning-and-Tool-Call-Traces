"""Prompt fragments that make the existing Planner calls also emit the abstraction IR."""

import json

from agentflow.models.ir.runtime import AbstractionTree, QueryAbstraction, render_operation

IR_VOCABULARY = """\
Variable types and id prefixes (ids are PREFIX_n with n = 1, 2, 3, ...; the prefix gives the type):
- ENT_n (entity): a person, organization, place, event, work, document, or other identifiable thing
- VAL_n (value): a literal such as a number, date, text, expression, list, or true/false
- REL_n (relation): a relation between its arguments, e.g. WRITTEN_BY, BIRTH_DATE
- FUNC_n (function): a computation, e.g. SUBTRACT, SOLVE, LONGER_OF

A fact is {"predicate": REL_n, "arguments": [ordered ENT/VAL ids]}. REL(a, b) reads "a REL b":
{"predicate": "REL_1", "arguments": ["ENT_1", "ENT_2"]} with REL_1 = WRITTEN_BY means "ENT_1 is written by ENT_2".

Operations. Use exactly these names and fields. They state WHAT must be accomplished, never which tool or data source:
- RESOLVE: {"operation": "RESOLVE", "constraints": [facts], "output": ENT_n or VAL_n}
  Find the output that makes all constraint facts true. The output must appear in the constraints.
- COMPUTE: {"operation": "COMPUTE", "function": FUNC_n, "inputs": [ordered ENT/VAL ids], "output": ENT_n or VAL_n}
  Apply the function to the inputs. The output must not be one of the inputs.
REL_n may only appear as a predicate, and FUNC_n only as a function.
Bindings are lists of {"variable": id, "value": concrete value}. A value is never an expression over other variables \
(not "VAL_1 / (VAL_2 * VAL_3)"); express such a value as a COMPUTE operation instead. REL and FUNC values are short, \
generic UPPER_SNAKE_CASE labels (e.g. BIRTH_DATE), never the name of a tool (e.g. not GROUND_GOOGLE_SEARCH)."""

QUERY_IR_INSTRUCTIONS = f"""\
Abstract representation (structured fields `abstract_query` and `initial_bindings`):
Express the query as a declarative dependency graph over typed variables, not as an execution plan. The graph must contain NO instance-specific information: replace every concrete entity, value, relation, and function by a variable, and record its concrete value only in `initial_bindings`.

{IR_VOCABULARY}

`abstract_query` = {{"operations": [operations], "targets": [ids whose values answer the query]}}
- Each variable is the output of at most one operation, and there are no dependency cycles.
- Every variable that is not the output of an operation (all REL_n and FUNC_n, and the given entities and values) MUST be bound in `initial_bindings`.
- Bind every REL and FUNC you use.
- Outputs of operations are unknown: do NOT bind them.
- Bind only values given in the question. Never bind a placeholder, type name, guess, or description. A symbol the question uses for an unknown (x, a, b) is given by the question: bind it to the symbol, e.g. {{"variable": "VAL_3", "value": "a"}}.
  Contrast (do not copy, use only as reference):
  ✗ {{"variable": "ENT_2", "value": "largest city"}}
  ✓ leave ENT_2 unbound and resolve it: {{"operation": "RESOLVE", "constraints": [{{"predicate": "REL_1", "arguments": ["ENT_1", "ENT_2"]}}], "output": "ENT_2"}} with ENT_1 = "Arizona", REL_1 = HAS_LARGEST_CITY
- One operation is one hop: never put two unknowns in one RESOLVE. Each unknown has its own id.
- The target has the type the question asks for: "whose author" is an ENT, "how long" is a VAL.
- Number ids per prefix in order of first appearance: operations in dependency order, and within an operation from left to right (constraints or function and inputs, then output). The ids are renumbered this way after generation.

Examples (do not copy, use only as reference):
1. "In which city was the author of The Glass Orchard born?"
abstract_query: {{"operations": [{{"operation": "RESOLVE", "constraints": [{{"predicate": "REL_1", "arguments": ["ENT_1", "ENT_2"]}}], "output": "ENT_2"}}, {{"operation": "RESOLVE", "constraints": [{{"predicate": "REL_2", "arguments": ["ENT_2", "ENT_3"]}}], "output": "ENT_3"}}], "targets": ["ENT_3"]}}
initial_bindings: [{{"variable": "ENT_1", "value": "The Glass Orchard"}}, {{"variable": "REL_1", "value": "WRITTEN_BY"}}, {{"variable": "REL_2", "value": "BORN_IN"}}]
2. "What is the remainder of 7^100 divided by 13?"
abstract_query: {{"operations": [{{"operation": "COMPUTE", "function": "FUNC_1", "inputs": ["VAL_1", "VAL_2", "VAL_3"], "output": "VAL_4"}}], "targets": ["VAL_4"]}}
initial_bindings: [{{"variable": "VAL_1", "value": "7"}}, {{"variable": "VAL_2", "value": "100"}}, {{"variable": "VAL_3", "value": "13"}}, {{"variable": "FUNC_1", "value": "MOD_POWER"}}]
3. "Whose author was born first: The Glass Orchard or Winter Lines?"
abstract_query: {{"operations": [{{"operation": "RESOLVE", "constraints": [{{"predicate": "REL_1", "arguments": ["ENT_1", "ENT_2"]}}], "output": "ENT_2"}}, {{"operation": "RESOLVE", "constraints": [{{"predicate": "REL_1", "arguments": ["ENT_3", "ENT_4"]}}], "output": "ENT_4"}}, {{"operation": "RESOLVE", "constraints": [{{"predicate": "REL_2", "arguments": ["ENT_2", "VAL_1"]}}], "output": "VAL_1"}}, {{"operation": "RESOLVE", "constraints": [{{"predicate": "REL_2", "arguments": ["ENT_4", "VAL_2"]}}], "output": "VAL_2"}}, {{"operation": "COMPUTE", "function": "FUNC_1", "inputs": ["ENT_2", "VAL_1", "ENT_4", "VAL_2"], "output": "ENT_5"}}], "targets": ["ENT_5"]}}
initial_bindings: [{{"variable": "ENT_1", "value": "The Glass Orchard"}}, {{"variable": "ENT_3", "value": "Winter Lines"}}, {{"variable": "REL_1", "value": "WRITTEN_BY"}}, {{"variable": "REL_2", "value": "BORN_ON"}}, {{"variable": "FUNC_1", "value": "BORN_EARLIER"}}]"""

GOAL_IR_INSTRUCTIONS = """\
Abstract goal (structured field `abstract_goal`): after choosing the tool and writing the sub-goal, list which of the abstract query operations above this step covers, as {"op_refs": [operation numbers]}.
- Operations are shown as RESOLVE[RELATION(arguments)] → output (find the output that makes the relation true) or COMPUTE(FUNCTION, [inputs]) → output; known values are shown as ID = "value".
- List every operation the sub-goal resolves: one, or several when the selected tool is meant to resolve them together (e.g. one search that finds an author and the author's birthplace, or the authors of two books).
- Each listed operation must be ready, or its missing inputs must be produced by another listed operation.
- A step that checks, confirms, or recomputes a value (found already or still sought) lists again the operation that produces that value; retrying an operation is allowed.
- If the sub-goal resolves or checks none of the listed operations, return {"op_refs": []}.

Example (do not copy, use only as reference):
Abstract Query Operations:
[0] RESOLVE[WRITTEN_BY(ENT_1 = "The Glass Orchard", ENT_2)] → ENT_2 (ready)
[1] RESOLVE[BORN_IN(ENT_2, ENT_3)] → ENT_3 (waits for ENT_2)
Sub-goal "Find the author of The Glass Orchard" → {"op_refs": [0]}
Sub-goal "Find the author of The Glass Orchard and the city where the author was born" → {"op_refs": [0, 1]}
Sub-goal "Confirm that Lena Marsh wrote The Glass Orchard" (after an earlier step found Lena Marsh) → {"op_refs": [0]}"""


def render_query_abstraction(abstraction: QueryAbstraction) -> str:
    """The part of the query abstraction that belongs in the query analysis text."""
    if abstraction.normalized_tools is None:
        return ""
    return f"Normalized Tools:\n{json.dumps(abstraction.normalized_tools)}"


def render_query_operations(tree: AbstractionTree) -> str:
    """Numbered query operations with known values and their state (resolved, ready, or waiting)."""
    env = tree.env
    lines = []
    for i, op in enumerate(env.operations):
        output = op["output"]
        if output in env.values:
            state = f"resolved: {output} = {json.dumps(env.values[output], ensure_ascii=False)}"
        elif env.missing_inputs(op):
            state = f"waits for {', '.join(env.missing_inputs(op))}"
        else:
            state = "ready"
        lines.append(f"[{i}] {render_operation(op, env.values)} ({state})")
    return "\n".join(lines)
