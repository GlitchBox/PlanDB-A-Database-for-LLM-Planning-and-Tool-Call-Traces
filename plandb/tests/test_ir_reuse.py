import ast
import importlib
import importlib.util
import json
import os
import sys
import types

import pytest

from agentflow.models.formatters import NextStep, QueryAnalysis
from agentflow.models.ir import AbstractionTree, build_query_abstraction
from agentflow.models.ir.reuse import (
    BACKTRACK_EXHAUSTED,
    BINDINGS_DIFFER,
    END_OF_TREE,
    EPSILON,
    NO_USABLE_CHILD,
    NOT_READY,
    NOTHING_BOUND,
    ROOT,
    TOOL_ERROR,
    TOOL_UNAVAILABLE,
    TreeReuse,
    TreeStore,
    VERIFIER_NO_VALUES,
    build_store,
    comparison_set,
    edge_key,
    forced_step,
    jaccard,
    key_text,
    label_key,
    label_pairs,
    normalize_value,
    path_from_output,
    query_value_order,
    score_store,
    similarity_weight,
    step_failure,
    step_resolution,
    step_triggers,
    tool_error,
)
from agentflow.models.memory import Memory

# The planner's available tools in a math run: each tool's TOOL_NAME, as runs record them.
TOOLS = ["Generalist_Solution_Generator_Tool", "Ground_Google_Search_Tool", "Python_Code_Generator_Tool",
         "Web_RAG_Search_Tool", "Wikipedia_RAG_Search_Tool"]
PYTHON = "Python_Code_Generator_Tool"
BASE = "Generalist_Solution_Generator_Tool"


# Two outputs of the baseline run (C0, 2026-10-23), trimmed to what the store reads. Runs record
# each tool by its TOOL_NAME (Python_Code_Generator_Tool), not by its run.sh name (Python_Coder_Tool).
C0_GAMEOF24_0 = {"pid": "0", "query_abstraction": {"valid": True, "fingerprint": "ec21bb5f86b0e8fde9c572ebc902413ca3ca53ce4a9032d347199d18dd063640", "abstract_query": {"operations": [{"operation": "COMPUTE", "function": "FUNC_1", "inputs": ["VAL_1", "VAL_2"], "output": "VAL_3"}], "targets": ["VAL_3"]}, "normalized_tools": ["Python_Code_Generator_Tool"]}, "abstraction_tree": {"status": "active", "frozen_at": None, "nodes": {"1": {"op_refs": [0], "serialized": "{\"operations\":[{\"function\":\"FUNC_1\",\"inputs\":[\"VAL_1\",\"VAL_2\"],\"operation\":\"COMPUTE\",\"output\":\"VAL_3\"}],\"targets\":[\"VAL_3\"]}"}}}, "memory": {"Action Step 1": {"tool_name": "Python_Code_Generator_Tool"}}}
# The planner's step 2 reply had neither a tool nor an abstract goal: the tree froze there.
C0_AIME24_29 = {"pid": "29", "query_abstraction": {"valid": True, "fingerprint": "bf01d143a4bf7bcd00baf05cc232e56e18eccd8e6bcdba90f41955d8d60c5537", "abstract_query": {"operations": [{"operation": "COMPUTE", "function": "FUNC_1", "inputs": ["VAL_1", "VAL_2"], "output": "VAL_3"}, {"operation": "COMPUTE", "function": "FUNC_2", "inputs": ["VAL_3", "VAL_4"], "output": "VAL_5"}], "targets": ["VAL_5"]}, "normalized_tools": ["Generalist_Solution_Generator_Tool", "Python_Code_Generator_Tool"]}, "abstraction_tree": {"status": "frozen", "frozen_at": 2, "nodes": {"1": {"op_refs": [0, 1], "serialized": "{}"}}}, "memory": {"Action Step 1": {"tool_name": "Python_Code_Generator_Tool"}, "Action Step 2": {"tool_name": None}}}


def compute(function, inputs, output):
    return {"operation": "COMPUTE", "function": function, "inputs": list(inputs), "output": output}


# (a + b) * c: the second operation needs the first one's output.
QUERY = {
    "operations": [compute("FUNC_1", ["VAL_1", "VAL_2"], "VAL_3"), compute("FUNC_2", ["VAL_3", "VAL_4"], "VAL_5")],
    "targets": ["VAL_5"],
}
SINGLE_QUERY = {"operations": [compute("FUNC_1", ["VAL_1", "VAL_2"], "VAL_3")], "targets": ["VAL_3"]}


def bindings(a, b="5", c="2"):
    return [{"variable": "VAL_1", "value": a}, {"variable": "VAL_2", "value": b}, {"variable": "VAL_4", "value": c},
            {"variable": "FUNC_1", "value": "ADD"}, {"variable": "FUNC_2", "value": "MULTIPLY"}]


# Paths as (op_refs, tool) per step. A and B share their first step; C does both operations at once.
PATH_A = (([0], PYTHON), ([1], PYTHON))
PATH_B = (([0], PYTHON), ([1], BASE))
PATH_C = (([0, 1], PYTHON),)


def build(query=QUERY, values=None):
    return build_query_abstraction(query, values or bindings("3"), [PYTHON], TOOLS)


def output_of(query=QUERY, values=None, steps=PATH_A, freeze_at=None, pid="0"):
    """The output JSON of a solved question whose steps covered `steps`."""
    tree = AbstractionTree(build(query, values))
    memory = {}
    for step, (ops, tool) in enumerate(steps, start=1):
        if step == freeze_at:
            tree.add_goal({"op_refs": [99]}, step)
        elif tree.active:
            tree.add_goal({"op_refs": ops}, step)
            tree.apply_output_values([(tree.env.operations[i]["output"], f"value-{step}-{i}") for i in ops])
        memory[f"Action Step {step}"] = {"tool_name": tool, "sub_goal": "with the numbers 3 and 5"}
    return json.loads(json.dumps({"pid": pid, "query_abstraction": tree.query.to_dict(),
                                  "abstraction_tree": tree.to_dict(), "memory": memory}))


def make_store(tmp_path, questions):
    """questions: {index: (steps, correct)} for gameof24 questions with the two-step query, or
    {index: (steps, correct, query)}."""
    outputs = []
    for index, spec in questions.items():
        steps, correct = spec[0], spec[1]
        query = spec[2] if len(spec) > 2 else QUERY
        outputs.append(("gameof24", index, output_of(query=query, values=bindings(str(index)), steps=steps), correct))
    path = tmp_path / "store.json"
    path.write_text(json.dumps(build_store("C0", outputs)))
    return TreeStore(str(path))


def reuse_for(store, index, experiment, run=1, values=None):
    reuse = TreeReuse(store, f"gameof24/{index}", experiment, run)
    query = build(values=values or bindings("7", "1", "4"))
    reuse.start(query)
    return reuse, AbstractionTree(query)


def take(reuse, tree, step, value=True, tools=TOOLS):
    """Take the next forced step and bind its outputs (unless value=False)."""
    node = reuse.next_node(tree, tools, step)
    if node is None:
        return None
    tree.add_goal({"op_refs": node["op_refs"]}, step)
    reuse.forced(step, node)
    tree.apply_output_values([(tree.env.operations[i]["output"], f"v{step}") for i in node["op_refs"]] if value else [])
    return node


# Paths and the store


def test_path_ends_where_the_tree_froze_or_the_steps_ran_out():
    path, end, skipped = path_from_output(output_of())
    assert [(p["op_refs"], p["tool"]) for p in path] == [([0], PYTHON), ([1], PYTHON)]
    assert end == "solve ended" and skipped == []
    path, end, skipped = path_from_output(output_of(freeze_at=2))
    assert len(path) == 1 and end == "tree frozen at step 2"


@pytest.mark.parametrize("dead_tool", [None, "", "No matched tool given: Calculator_Tool"])
def test_steps_whose_tool_was_not_recognised_are_skipped_and_the_next_step_connects(dead_tool):
    # 1: Python [0]   2: tool not recognised (a retry of [0])   3: Python [1]
    path, end, skipped = path_from_output(output_of(steps=(([0], PYTHON), ([0], dead_tool), ([1], PYTHON))))
    assert [(p["op_refs"], p["tool"]) for p in path] == [([0], PYTHON), ([1], PYTHON)]
    assert skipped == [2] and end == "solve ended"


def test_any_recorded_tool_name_is_kept():
    path, _, _ = path_from_output(output_of(steps=(([0], "Some_Future_Tool"), ([1], BASE))))
    assert [p["tool"] for p in path] == ["Some_Future_Tool", BASE]


def test_real_baseline_outputs():
    path, end, skipped = path_from_output(C0_GAMEOF24_0)
    assert path == [{"op_refs": [0], "tool": "Python_Code_Generator_Tool",
                     "abstract_goal": C0_GAMEOF24_0["abstraction_tree"]["nodes"]["1"]["serialized"], "step": 1}]
    assert end == "solve ended" and skipped == []
    path, end, skipped = path_from_output(C0_AIME24_29)
    assert [p["op_refs"] for p in path] == [[0, 1]] and end == "tree frozen at step 2" and skipped == []
    store = build_store("C0", [("gameof24", 0, C0_GAMEOF24_0, True), ("aime24", 29, C0_AIME24_29, False)])
    assert all(q["eligible"] for q in store["questions"].values()) and len(store["trees"]) == 2


def test_store_merges_identical_steps_and_keeps_no_values(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 1: (PATH_A, False), 2: (PATH_B, True), 3: (PATH_C, True)})
    tree = store.tree(build().fingerprint)
    nodes = tree["nodes"]
    assert sorted(nodes[ROOT]["sources"]) == ["gameof24/0", "gameof24/1", "gameof24/2", "gameof24/3"]
    first = {nodes[c]["tool"] + str(nodes[c]["op_refs"]): nodes[c] for c in nodes[ROOT]["children"]}
    assert set(first) == {f"{PYTHON}[0]", f"{PYTHON}[0, 1]"}
    shared = first[f"{PYTHON}[0]"]
    assert sorted(shared["sources"]) == ["gameof24/0", "gameof24/1", "gameof24/2"]
    second = {nodes[c]["tool"]: nodes[c] for c in shared["children"]}
    assert sorted(second[PYTHON]["sources"]) == ["gameof24/0", "gameof24/1"]  # A twice: one node
    assert second[BASE]["sources"] == ["gameof24/2"] and second[BASE]["ended"] == ["gameof24/2"]
    assert len(nodes) == 5  # root, [0], [0]→[1] Python, [0]→[1] Base, [0,1]
    text = json.dumps(tree)
    for value in ('"3"', '"5"', "ADD", "MULTIPLY", "value-1", "numbers 3 and 5"):
        assert value not in text
    assert store.questions["gameof24/0"]["others_sharing"] == 3


def test_a_skipped_step_does_not_split_identical_paths(tmp_path):
    with_dead_step = (([0], PYTHON), ([0], None), ([1], PYTHON))
    store = make_store(tmp_path, {0: (PATH_A, True), 1: (with_dead_step, True)})
    nodes = store.tree(build().fingerprint)["nodes"]
    assert len(nodes) == 3  # root, [0], [0]→[1]: both questions share them
    assert all(sorted(n["sources"]) == ["gameof24/0", "gameof24/1"] for n in nodes.values())
    assert store.questions["gameof24/1"]["skipped_steps"] == [2]


def test_store_lists_why_questions_are_not_eligible(tmp_path):
    invalid = output_of()
    invalid["query_abstraction"]["valid"] = False
    store = build_store("C0", [
        ("aime24", 0, invalid, True),
        ("aime24", 1, output_of(freeze_at=1), True),
        ("aime24", 2, None, None),
        ("aime24", 3, output_of(), None),
        ("aime24", 4, output_of(query=SINGLE_QUERY, steps=(([0], PYTHON),)), False),
        ("aime24", 5, output_of(query=SINGLE_QUERY, steps=(([0], None),)), True),
    ])
    reasons = {q: e["reason"] for q, e in store["questions"].items()}
    assert reasons == {"aime24/0": "query invalid", "aime24/1": "no node (tree frozen at step 1)",
                       "aime24/2": "no output file", "aime24/3": "not scored", "aime24/4": None,
                       "aime24/5": "no step with a recognised tool"}
    assert store["questions"]["aime24/5"]["skipped_steps"] == [1]
    assert store["questions"]["aime24/4"]["others_sharing"] == 0
    assert len(store["trees"]) == 1


# Experiment "own": own path only


def test_own_follows_only_the_questions_own_path(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True), 3: (PATH_C, True)})
    for run in (1, 2, 3, 4):
        reuse, tree = reuse_for(store, 2, experiment="own", run=run)
        assert take(reuse, tree, 1)["op_refs"] == [0]
        assert take(reuse, tree, 2)["tool"] == BASE
        assert reuse.next_node(tree, TOOLS, 3) is None
        record = reuse.to_dict()
        assert record["end"]["reason"] == END_OF_TREE and record["reached_end"] and record["forced_steps"] == 2
        assert all(s["children"] == 1 for s in record["steps"])


def test_own_without_an_own_path_is_no_match(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True)})
    reuse, tree = reuse_for(store, 9, experiment="own")
    assert not reuse.following and reuse.to_dict()["state"] == "no match"
    assert reuse.to_dict()["others_sharing"] == 1 and not reuse.to_dict()["own_in_store"]


# Experiment "other": other questions' paths only


def test_other_hides_nodes_only_the_question_created(tmp_path):
    # Question 3's own path (C) is its alone; question 2 shares the first step with 0.
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, False), 3: (PATH_C, True)})
    reuse, tree = reuse_for(store, 3, experiment="other")
    node = take(reuse, tree, 1)
    assert node["op_refs"] == [0]  # [0,1] was only question 3's
    record = reuse.to_dict()
    assert record["steps"][0]["own"] is False and record["left_own_path_at"] == 1 and record["own_prefix"] == 0
    # Question 2: the shared first step stays, its own second step is hidden.
    reuse, tree = reuse_for(store, 2, experiment="other")
    assert take(reuse, tree, 1)["op_refs"] == [0]
    assert take(reuse, tree, 2)["tool"] == PYTHON
    record = reuse.to_dict()
    assert [s["own"] for s in record["steps"]] == [True, False]
    assert record["own_prefix"] == 1 and record["left_own_path_at"] == 2
    assert record["steps"][1]["others"] == 1 and record["steps"][1]["others_correct"] == 1


def test_other_without_another_question_is_no_match(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 5: ((([0], PYTHON),), True, SINGLE_QUERY)})
    reuse, tree = reuse_for(store, 0, experiment="other")
    assert reuse.to_dict()["state"] == "no match" and reuse.to_dict()["own_in_store"]
    assert reuse.next_node(tree, TOOLS, 1) is None


def test_choice_is_uniform_among_usable_children_and_seeded_by_question_and_run(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True), 3: (PATH_C, True)})

    def first_choices(index, run):
        reuse, tree = reuse_for(store, index, experiment="other", run=run)
        node = take(reuse, tree, 1)
        second = take(reuse, tree, 2)
        return node["id"], second["id"] if second else None

    assert first_choices(9, 1) == first_choices(9, 1)  # reproducible
    picks = {first_choices(9, run) for run in range(1, 30)}
    assert len(picks) == 3  # [0,1]; [0] then Python; [0] then Base
    across_questions = {first_choices(i, 1) for i in range(10, 40)}
    assert len(across_questions) == 3


def test_unusable_children_are_skipped(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True)})
    for run in range(1, 10):
        reuse, tree = reuse_for(store, 9, experiment="other", run=run)
        take(reuse, tree, 1)
        node = take(reuse, tree, 2, tools=[PYTHON])  # Base_Generator_Tool is not available
        assert node["tool"] == PYTHON
        assert reuse.to_dict()["steps"][1]["children"] == 2 and reuse.to_dict()["steps"][1]["usable"] == 1


def test_reuse_ends_when_no_child_is_usable(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True)})
    reuse, tree = reuse_for(store, 9, experiment="other")
    take(reuse, tree, 1, value=False)  # the verifier gave no value for the first output
    assert reuse.next_node(tree, TOOLS, 2) is None
    record = reuse.to_dict()
    assert record["state"] == "left tree" and record["end"]["reason"] == NOT_READY and not record["reached_end"]
    assert tree.active  # the readiness check does not freeze the question's tree
    tree.env.values[tree.env.operations[0]["output"]] = "8"
    assert reuse.next_node(tree, TOOLS, 3) is None  # reuse does not resume
    reuse, tree = reuse_for(store, 9, experiment="other")
    take(reuse, tree, 1)
    assert reuse.next_node(tree, ["Wikipedia_Search_Tool"], 2) is None
    assert reuse.to_dict()["end"]["reason"] == TOOL_UNAVAILABLE


def test_forced_step_is_written_from_the_current_bindings(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True)})
    reuse, tree = reuse_for(store, 9, experiment="other")
    node = reuse.next_node(tree, TOOLS, 1)
    step = forced_step(node, tree)
    assert step["sub_goal"].startswith("Compute ") and "ADD(" in step["sub_goal"]
    assert '"7"' in step["sub_goal"] and '"1"' in step["sub_goal"] and '"0"' not in step["sub_goal"]
    assert step["context"].startswith("Known values: ") and '"7"' in step["context"]


def test_experiment_must_be_own_other_or_all(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True)})
    with pytest.raises(ValueError):
        TreeReuse(store, "gameof24/0", "both", 1)


# Experiment "all": own path and other questions' paths


def test_all_follows_own_and_other_questions_paths(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True), 3: (PATH_C, True)})
    seen = set()
    for run in range(1, 30):
        reuse, tree = reuse_for(store, 2, experiment="all", run=run)
        first = take(reuse, tree, 1)
        second = take(reuse, tree, 2)
        seen.add((tuple(first["op_refs"]), second["tool"] if second else None))
        record = reuse.to_dict()
        assert record["experiment"] == "all" and record["steps"][0]["children"] == 2  # own [0] and 3's [0,1]
    # Its own path (Base), question 0's second step (Python), and question 3's single step.
    assert seen == {((0,), BASE), ((0,), PYTHON), ((0, 1), None)}


# Bindings: REL/FUNC values on the edges


# Two independent operations, both targets: the structure cannot tell them apart.
TWIN_QUERY = {"operations": [compute("FUNC_1", ["VAL_1", "VAL_2"], "VAL_3"), compute("FUNC_2", ["VAL_4", "VAL_5"], "VAL_6")],
              "targets": ["VAL_3", "VAL_6"]}


def functions(f1, f2, query=QUERY):
    values = [{"variable": v, "value": str(i + 2)} for i, v in enumerate(["VAL_1", "VAL_2", "VAL_4", "VAL_5"])
              if query is TWIN_QUERY or v != "VAL_5"]
    return values + [{"variable": "FUNC_1", "value": f1}, {"variable": "FUNC_2", "value": f2}]


def make_binding_store(tmp_path, questions, bindings=True):
    """questions: {index: (steps, correct, (FUNC_1, FUNC_2)[, query])}."""
    outputs = []
    for index, spec in questions.items():
        steps, correct, (f1, f2) = spec[:3]
        query = spec[3] if len(spec) > 3 else QUERY
        outputs.append(("gameof24", index, output_of(query=query, values=functions(f1, f2, query), steps=steps), correct))
    path = tmp_path / ("store_bindings.json" if bindings else "store.json")
    path.write_text(json.dumps(build_store("C0", outputs, bindings=bindings)))
    return TreeStore(str(path))


def binding_reuse_for(store, index, f1, f2, experiment="other", run=1, query=QUERY):
    reuse = TreeReuse(store, f"gameof24/{index}", experiment, run)
    abstraction = build(query=query, values=functions(f1, f2, query))
    reuse.start(abstraction)
    return reuse, AbstractionTree(abstraction)


def test_values_are_normalized():
    assert normalize_value(" solve 24-game ") == "SOLVE_24_GAME"
    assert normalize_value("Solve_24  Game") == "SOLVE_24_GAME"


def test_edges_without_bindings_keep_their_old_key():
    assert edge_key([1, 0], PYTHON) == '{"op_refs":[0,1],"tool":"Python_Code_Generator_Tool"}'
    assert edge_key([0], PYTHON, ["ADD"]) == '{"op_refs":[0],"tool":"Python_Code_Generator_Tool","values":["ADD"]}'


def test_value_order_breaks_ties_by_value_and_keeps_the_fingerprint():
    # A writes the sum first, B the product first: canonicalization keeps the written order.
    a = build(query=TWIN_QUERY, values=functions("ADD", "MULTIPLY", TWIN_QUERY))
    b = build(query=TWIN_QUERY, values=functions("multiply", "add", TWIN_QUERY))
    assert a.fingerprint == b.fingerprint
    order_a, order_b = (query_value_order(q.to_dict()) for q in (a, b))
    assert order_a.to_store == [0, 1] and not order_a.changed and order_a.fingerprint_ok
    assert order_b.to_store == [1, 0] and order_b.to_own == [1, 0] and order_b.changed and order_b.fingerprint_ok
    assert order_a.edge_values([0]) == order_b.edge_values([0]) == ["ADD"]
    assert order_b.store_refs([1]) == [0] and order_b.own_refs([0]) == [1]
    # Without ties the canonical order is kept, and values come in slot order.
    order = query_value_order(build(values=functions("ADD", "MULTIPLY")).to_dict())
    assert order.to_store == [0, 1] and not order.changed and order.edge_values([0, 1]) == ["ADD", "MULTIPLY"]


def test_value_order_merges_the_same_step_written_in_another_order(tmp_path):
    # Both did the sum first: A's op [0], B's op [1].
    questions = {0: ((([0], PYTHON), ([1], PYTHON)), True, ("ADD", "MULTIPLY"), TWIN_QUERY),
                 1: ((([1], PYTHON), ([0], PYTHON)), True, ("MULTIPLY", "ADD"), TWIN_QUERY)}
    twin_fingerprint = build(query=TWIN_QUERY, values=functions("ADD", "MULTIPLY", TWIN_QUERY)).fingerprint
    without = make_binding_store(tmp_path, questions, bindings=False)
    nodes = without.tree(twin_fingerprint)["nodes"]
    assert sorted(nodes[c]["op_refs"] for c in nodes[ROOT]["children"]) == [[0], [1]]  # split by writing order
    store = make_binding_store(tmp_path, questions)
    assert store.bindings and not without.bindings
    nodes = store.tree(twin_fingerprint)["nodes"]
    first = [nodes[c] for c in nodes[ROOT]["children"]]
    assert len(first) == 1 and first[0]["op_refs"] == [0] and first[0]["values"] == ["ADD"]
    assert sorted(first[0]["sources"]) == ["gameof24/0", "gameof24/1"]
    assert store.questions["gameof24/1"]["value_order"] == {"changed": True, "fingerprint_ok": True}
    # D writes the product first: the stored step "store op [0], ADD" is D's own op [1].
    reuse, tree = binding_reuse_for(store, 9, "MULTIPLY", "ADD", query=TWIN_QUERY)
    node = take(reuse, tree, 1)
    assert node["op_refs"] == [1] and node["store_op_refs"] == [0]
    assert tree.nodes[1].op_refs == [1] and tree.env.operations[1]["function"] in tree.env.values
    assert tree.env.values[tree.env.operations[1]["function"]] == "ADD"
    assert reuse.to_dict()["value_order"]["changed"] and reuse.to_dict()["steps"][0]["values"] == ["ADD"]


def test_values_are_part_of_the_node_id(tmp_path):
    # P: ADD then MULTIPLY; Q: SUBTRACT then DIVIDE. They share no node.
    store = make_binding_store(tmp_path, {0: (PATH_A, True, ("ADD", "MULTIPLY")), 1: (PATH_A, True, ("SUBTRACT", "DIVIDE"))})
    nodes = store.tree(build().fingerprint)["nodes"]
    assert len(nodes) == 5 and len(nodes[ROOT]["children"]) == 2
    assert all(len(n["sources"]) == 1 for i, n in nodes.items() if i != ROOT)
    text = json.dumps(nodes)
    assert '"2"' not in text and '"3"' not in text  # no ENT/VAL values
    # R (ADD, DIVIDE) takes P's first step, then stops: Q's DIVIDE step hangs under SUBTRACT.
    reuse, tree = binding_reuse_for(store, 9, "ADD", "DIVIDE")
    assert take(reuse, tree, 1)["values"] == ["ADD"]
    assert reuse.next_node(tree, TOOLS, 2) is None
    record = reuse.to_dict()
    assert record["bindings"] and record["end"]["reason"] == BINDINGS_DIFFER and record["forced_steps"] == 1
    assert "MULTIPLY" in record["end"]["detail"] and "DIVIDE" in record["end"]["detail"]


def test_a_tree_matches_even_when_no_first_step_has_the_questions_values(tmp_path):
    store = make_binding_store(tmp_path, {0: (PATH_A, True, ("ADD", "MULTIPLY"))})
    reuse, tree = binding_reuse_for(store, 9, "SUBTRACT", "MULTIPLY")
    assert reuse.to_dict()["found"]
    assert reuse.next_node(tree, TOOLS, 1) is None
    assert reuse.to_dict()["end"]["reason"] == BINDINGS_DIFFER and reuse.to_dict()["state"] == "left tree"


def test_only_children_with_matching_values_are_chosen(tmp_path):
    store = make_binding_store(tmp_path, {0: (PATH_A, True, ("ADD", "MULTIPLY")), 1: (PATH_B, True, ("ADD", "DIVIDE"))})
    for run in range(1, 15):
        reuse, tree = binding_reuse_for(store, 9, "ADD", "DIVIDE", run=run)
        take(reuse, tree, 1)
        assert take(reuse, tree, 2)["tool"] == BASE  # question 1's step; question 0's has MULTIPLY
        assert reuse.to_dict()["steps"][1]["children"] == 2 and reuse.to_dict()["steps"][1]["usable"] == 1


def test_store_predicts_hits_with_and_without_bindings(tmp_path):
    questions = {0: (PATH_A, True, ("ADD", "MULTIPLY")), 1: (PATH_A, True, ("SUBTRACT", "MULTIPLY")),
                 2: (PATH_B, False, ("ADD", "DIVIDE"))}
    without = make_binding_store(tmp_path, questions, bindings=False)
    store = make_binding_store(tmp_path, questions)
    hits = {q: (without.questions[q]["predicted_hit"]["other"], store.questions[q]["predicted_hit"]["other"])
            for q in store.questions}
    assert hits == {"gameof24/0": (True, True), "gameof24/1": (True, False), "gameof24/2": (True, True)}
    assert all(store.questions[q]["predicted_hit"]["all"] for q in store.questions)


# Planner


@pytest.fixture
def planner_module(monkeypatch):
    try:
        importlib.import_module("PIL.Image")
    except ImportError:
        pil = types.ModuleType("PIL")
        pil.Image = types.ModuleType("PIL.Image")
        monkeypatch.setitem(sys.modules, "PIL", pil)
        monkeypatch.setitem(sys.modules, "PIL.Image", pil.Image)
    factory = types.ModuleType("agentflow.engine.factory")
    factory.create_llm_engine = lambda *args, **kwargs: None
    monkeypatch.setitem(sys.modules, "agentflow.engine.factory", factory)
    monkeypatch.delitem(sys.modules, "agentflow.models.planner", raising=False)
    return importlib.import_module("agentflow.models.planner")


class FakeEngine:
    def __init__(self, reply):
        self.reply = reply
        self.prompts = []

    def __call__(self, prompt, **kwargs):
        self.prompts.append(prompt)
        return self.reply(prompt)


def make_planner(planner_module, reuse=None):
    planner = planner_module.Planner("fake", "fake", toolbox_metadata={}, available_tools=TOOLS, tree_reuse=reuse)
    planner.llm_engine_fixed = FakeEngine(lambda _: QueryAnalysis(
        concise_summary="s", required_skills="r", relevant_tools="t", additional_considerations="a",
        normalized_tools=[PYTHON], abstract_query=QUERY, initial_bindings=bindings("7", "1", "4")))
    planner.llm_engine = FakeEngine(lambda _: NextStep(
        justification="j", context="c", sub_goal="planned", tool_name=PYTHON, abstract_goal={"op_refs": [1]}))
    return planner


def run_steps(planner, steps, values_after=None):
    """Analysis, then `steps` steps; after each step, the verifier's value for the step's outputs."""
    json_data = {}
    analysis = planner.analyze_query("q", None, json_data)
    for step in range(1, steps + 1):
        planner.generate_next_step("q", None, analysis, Memory(), step, 10, json_data)
        requested = [var for var, _ in planner.output_requests()]
        value = (values_after or {}).get(step)
        planner.apply_output_values(step, [(var, value) for var in requested] if value else [], json_data)
    return json_data


def test_planner_without_a_match_runs_as_without_a_store(tmp_path, planner_module):
    store = make_store(tmp_path, {0: (PATH_A, True)})
    plain = make_planner(planner_module)
    with_store = make_planner(planner_module, TreeReuse(store, "gameof24/9", "own", 1))  # no own path
    a = run_steps(plain, 2, {1: "8"})
    b = run_steps(with_store, 2, {1: "8"})
    assert plain.llm_engine.prompts == with_store.llm_engine.prompts and len(plain.llm_engine.prompts) == 2
    record = b.pop("tree_reuse")
    assert a == b
    assert record["state"] == "no match" and [s["how"] for s in record["steps"]] == ["planned", "planned"]


def test_planner_forces_steps_while_a_child_is_usable(tmp_path, planner_module):
    store = make_store(tmp_path, {0: (PATH_A, True)})
    planner = make_planner(planner_module, TreeReuse(store, "gameof24/9", "other", 1))
    json_data = run_steps(planner, 3, {1: "8", 2: "32"})
    assert len(planner.llm_engine.prompts) == 1  # steps 1 and 2 forced, step 3 planned
    assert "Abstract Query Operations" in planner.llm_engine.prompts[0]
    assert json_data["action_predictor_1_prompt"] is None
    assert '"7"' in json_data["action_predictor_1_response"] and '"8"' in json_data["action_predictor_2_response"]
    assert json_data["abstract_goal_1"]["op_refs"] == [0] and json_data["abstract_goal_2"]["op_refs"] == [1]
    record = json_data["tree_reuse"]
    assert record["experiment"] == "other" and record["run"] == 1
    assert record["state"] == "left tree" and record["end"]["reason"] == END_OF_TREE and record["reached_end"]
    assert [s["how"] for s in record["steps"]] == ["forced", "forced", "planned"]
    assert planner.tree.active


def test_planner_returns_to_planning_when_no_child_is_usable(tmp_path, planner_module):
    store = make_store(tmp_path, {0: (PATH_A, True)})
    planner = make_planner(planner_module, TreeReuse(store, "gameof24/9", "other", 1))
    json_data = run_steps(planner, 2)  # no value after step 1
    assert len(planner.llm_engine.prompts) == 1
    record = json_data["tree_reuse"]
    assert record["end"]["reason"] == NOT_READY and record["forced_steps"] == 1
    assert [s["how"] for s in record["steps"]] == ["forced", "planned"]


# build_store.py


def load_build_store(monkeypatch, test_dir):
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test", "tree_reuse", "build_store.py")
    spec = importlib.util.spec_from_file_location("build_store_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "TEST_DIR", str(test_dir))
    return module


def make_baseline(test_dir, task, questions, invalid=(), missing=()):
    data = test_dir / task / "data"
    data.mkdir(parents=True)
    (data / "data.json").write_text(json.dumps([{"pid": str(i)} for i in range(questions)]))
    results = test_dir / task / "results" / "C0"
    results.mkdir(parents=True)
    scores = {}
    for i in range(questions):
        if i in missing:
            continue
        output = output_of(values=bindings(str(i)), steps=PATH_A if i % 2 else PATH_B, pid=str(i))
        if i in invalid:
            output["query_abstraction"]["valid"] = False
        (results / f"output_{i}.json").write_text(json.dumps(output))
        scores[str(i)] = {"true_false": i % 3 == 0}
    (results / "finalresults_direct_output.json").write_text(json.dumps(scores))


def test_build_store_script_writes_the_merged_store(tmp_path, monkeypatch, capsys):
    make_baseline(tmp_path, "aime24", 3, invalid=(0,))
    make_baseline(tmp_path, "amc23", 2, missing=(1,))
    make_baseline(tmp_path, "gameof24", 4)
    module = load_build_store(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_store.py", "--label", "C0", "--scorer", "judge"])
    module.main()
    store = TreeStore(str(tmp_path / "tree_reuse" / "C0" / "store.json"))
    assert store.baseline_label == "C0" and len(store.trees) == 1
    assert store.questions["aime24/0"]["reason"] == "query invalid"
    assert store.questions["amc23/1"]["reason"] == "no output file"
    assert sum(q["eligible"] for q in store.questions.values()) == 7
    assert store.correct("gameof24/3") and not store.correct("gameof24/1")
    assert "predicted hits in experiment other" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # does not overwrite
        module.main()


def test_build_store_script_with_the_offline_scorer(tmp_path, monkeypatch, capsys):
    make_baseline(tmp_path, "aime24", 3, invalid=(0,))
    make_baseline(tmp_path, "amc23", 2, missing=(1,))
    make_baseline(tmp_path, "gameof24", 4)
    for task in ("aime24", "amc23", "gameof24"):  # the offline scorer must not need the judge's scores
        results = tmp_path / task / "results" / "C0"
        (results / "finalresults_direct_output.json").unlink()
        for path in results.glob("output_*.json"):  # every output wrong except aime24/1
            output = json.loads(path.read_text())
            right = task == "aime24" and path.name == "output_1.json"
            output.update(query="Use [1, 2, 3, 4] to make 24.", answer="5",
                          direct_output="<answer>5</answer>" if right else "<answer>6</answer> Answer: 1+2+3+4")
            path.write_text(json.dumps(output))
    module = load_build_store(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_store.py", "--label", "C0"])  # --scorer offline is the default
    module.main()
    store = TreeStore(str(tmp_path / "tree_reuse" / "C0" / "store.json"))
    # the same eligible questions as with the judge's scores: every output is scored
    assert sum(q["eligible"] for q in store.questions.values()) == 7
    assert store.correct("aime24/1") and not store.correct("aime24/2")
    assert "correctness from the offline scorer" in capsys.readouterr().out


def test_build_store_script_with_bindings(tmp_path, monkeypatch, capsys):
    for task in ("aime24", "amc23", "gameof24"):
        make_baseline(tmp_path, task, 3)
    module = load_build_store(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_store.py", "--label", "C0", "--bindings", "--scorer", "judge"])
    module.main()
    store = TreeStore(str(tmp_path / "tree_reuse" / "C0" / "store_bindings.json"))
    assert store.bindings and all("values" in n for t in store.trees.values() for i, n in t["nodes"].items() if i != ROOT)
    out = capsys.readouterr().out
    assert "Store with bindings" in out and "value ordering changed the operation order of 0 questions" in out
    assert not (tmp_path / "tree_reuse" / "C0" / "store.json").exists()


def test_planner_forced_step_with_bindings(tmp_path, planner_module):
    store = make_binding_store(tmp_path, {0: (PATH_A, True, ("ADD", "MULTIPLY"))})
    planner = make_planner(planner_module, TreeReuse(store, "gameof24/9", "other", 1))
    json_data = run_steps(planner, 3, {1: "8", 2: "32"})
    assert len(planner.llm_engine.prompts) == 1
    assert "values matched: ['ADD']" in json_data["action_predictor_1_response"]
    assert json_data["abstract_goal_2"]["op_refs"] == [1]
    assert json_data["tree_reuse"]["bindings"] and json_data["tree_reuse"]["end"]["reason"] == END_OF_TREE


# Node scoring: scored store and choice modes


def labelled(f1, f2, a="7"):
    """Bindings of the two-step query with the functions f1 and f2."""
    return [{"variable": "VAL_1", "value": a}, {"variable": "VAL_2", "value": "1"}, {"variable": "VAL_4", "value": "4"},
            {"variable": "FUNC_1", "value": f1}, {"variable": "FUNC_2", "value": f2}]


def make_scored_store(tmp_path, questions, name="store_scored.json"):
    """questions: {index: (steps, correct)} for gameof24 questions with the two-step query (ADD, MULTIPLY)."""
    outputs = [("gameof24", i, output_of(values=bindings(str(i)), steps=steps), correct)
               for i, (steps, correct) in questions.items()]
    path = tmp_path / name
    path.write_text(json.dumps(score_store(build_store("C0", outputs), outputs), indent=1))
    return TreeStore(str(path))


def scored_reuse(store, index, choice, values=None, run=1):
    reuse = TreeReuse(store, f"gameof24/{index}", "all", run, choice=choice)
    query = build(values=values or bindings("7", "1", "4"))
    reuse.start(query)
    return reuse, AbstractionTree(query)


def scores_at_second_step(reuse, tree):
    """Take the first step, then the second; the second step's choice record."""
    take(reuse, tree, 1)
    take(reuse, tree, 2)
    return reuse.steps[-1]["choice"]


def test_label_key_and_jaccard_follow_the_spec_example():
    query = build(values=labelled("mod power", "COUNT-TRIPLES"))
    key = label_key(query.abstract_query, query.initial_bindings)
    assert key == [["MOD_POWER"], ["COUNT_TRIPLES"]]
    stored = [["MOD_POWER"], ["PRIME_CHECK"]]
    assert jaccard(label_pairs(stored), label_pairs(key)) == pytest.approx(1 / 3)
    assert jaccard(label_pairs(stored, [0]), label_pairs(key, [0])) == 1
    assert jaccard(label_pairs(stored, [1]), label_pairs(key, [1])) == 0
    assert similarity_weight(label_pairs(stored, [1]), label_pairs(key, [1])) == EPSILON
    assert jaccard(frozenset(), frozenset()) == 1
    assert key_text(key) == '[["MOD_POWER"],["COUNT_TRIPLES"]]'


def test_resolution_counts_outputs_no_later_step_changed_and_flags_verifier_failures():
    output = {"abstraction_tree": {"nodes": {
        "1": {"outputs": ["VAL_3"], "resolved": {"VAL_3": "8"}},
        "2": {"outputs": ["VAL_3", "VAL_5"], "resolved": {"VAL_3": "9", "VAL_5": "36"}},
        "3": {"outputs": ["VAL_5"], "resolved": {"VAL_5": "36"}},
        "4": {"outputs": ["VAL_5"], "resolved": {}},
        "5": {"outputs": ["VAL_5"], "resolved": {}}}},
        "verifier_1_response": "analysis='ok' stop_signal=False output_values=[{'variable': 'VAL_3', 'value': '8'}]",
        "verifier_4_response": "analysis='none found' stop_signal=False output_values=[]",
        "verifier_5_response": '{"analysis": "cut off at the li'}
    assert step_resolution(output, 1) == (0.0, False)  # step 2 changed VAL_3
    assert step_resolution(output, 2) == (1.0, False)  # the same value again later is no change
    assert step_resolution(output, 3) == (1.0, False)
    assert step_resolution(output, 4) == (0.0, False)  # the verifier gave no value: unresolved, not a failure
    assert step_resolution(output, 5) == (0.0, True)
    assert step_resolution({"abstraction_tree": {"nodes": {"1": {"outputs": ["VAL_3"], "resolved": {}}}},
                            "verifier_1_response": "analysis='x' stop_signal=True output_values=None"}, 1) == (0.0, True)


def test_score_store_adds_per_key_totals_and_keeps_the_trees(tmp_path):
    outputs = [("gameof24", 0, output_of(values=bindings("0"), steps=PATH_A), True),
               ("gameof24", 1, output_of(values=bindings("1"), steps=PATH_A), False),
               ("gameof24", 2, output_of(values=labelled("ADD", "POWER", "2"), steps=PATH_B), True),
               ("gameof24", 3, output_of(values=bindings("3"), steps=PATH_C), None)]  # not eligible (no score)
    outputs[1][2]["verifier_2_response"] = "not JSON"
    store = build_store("C0", outputs)
    scored = score_store(store, outputs)
    assert list(scored)[:3] == ["baseline_label", "bindings", "scoring"]
    assert scored["scoring"]["visits"] == 6 and scored["scoring"]["verifier_failures"] == 1
    strip = lambda t: {i: {k: v for k, v in n.items() if k not in ("rows", "resolution", "verifier_failed")}
                       for i, n in t["nodes"].items()}
    assert {f: strip(t) for f, t in scored["trees"].items()} == {f: strip(t) for f, t in store["trees"].items()}
    nodes = next(iter(scored["trees"].values()))["nodes"]
    first = nodes[nodes[ROOT]["children"][0]]
    assert first["rows"] == {'[["ADD"],["MULTIPLY"]]': {"N": 2, "R": 2.0, "E": 1, "end": 0},
                             '[["ADD"],["POWER"]]': {"N": 1, "R": 1.0, "E": 1, "end": 0}}
    python_child = next(nodes[c] for c in first["children"] if nodes[c]["tool"] == PYTHON)
    assert python_child["rows"] == {'[["ADD"],["MULTIPLY"]]': {"N": 2, "R": 1.0, "E": 1, "end": 2}}
    assert python_child["resolution"] == {"gameof24/0": 1.0, "gameof24/1": 0.0}
    assert python_child["verifier_failed"] == ["gameof24/1"]
    assert scored["questions"]["gameof24/2"]["key"] == [["ADD"], ["POWER"]]
    assert "key" not in scored["questions"]["gameof24/3"]
    assert comparison_set(scored) == ["gameof24/0", "gameof24/1", "gameof24/2"]  # the first node has two children
    with pytest.raises(ValueError):  # the outputs must be the ones the store was built from
        score_store(store, [("gameof24", 0, output_of(values=bindings("0"), steps=PATH_C), True)])


def test_scores_reproduce_the_worked_example(tmp_path):
    """Spec section 4: children B (Python) and C (Base) of node A, which covers op1."""
    outputs = [("gameof24", 0, output_of(values=bindings("0"), steps=PATH_A), True),
               ("gameof24", 1, output_of(values=bindings("1"), steps=PATH_B), True)]
    store = score_store(build_store("C0", outputs), outputs)
    nodes = next(iter(store["trees"].values()))["nodes"]
    a = nodes[nodes[ROOT]["children"][0]]
    b, c = sorted((nodes[i] for i in a["children"]), key=lambda n: n["tool"] != PYTHON)
    row = lambda n, r, e: {"N": n, "R": r, "E": e, "end": 0}
    b["rows"] = {key_text([["MOD_POWER"], ["PRIME_CHECK"]]): row(3, 3, 2),
                 key_text([["MOD_POWER"], ["COUNT_TRIPLES"]]): row(2, 1, 1)}
    c["rows"] = {key_text([["FACTOR"], ["COUNT_TRIPLES"]]): row(4, 4, 4),
                 key_text([["MOD_POWER"], ["COUNT_TRIPLES"]]): row(1, 1, 1)}
    path = tmp_path / "store_scored.json"
    path.write_text(json.dumps(store))
    expected = {"scheme2": {b["id"]: (0.50, 0.54, 0.52), c["id"]: (0.92, 0.85, 0.88)},
                "scheme1": {b["id"]: (0.75, 0.58, 0.67), c["id"]: (0.92, 0.92, 0.92)}}
    for scheme in ("scheme1", "scheme2"):
        reuse, tree = scored_reuse(TreeStore(str(path)), 9, scheme, values=labelled("MOD_POWER", "COUNT_TRIPLES"))
        choice = scores_at_second_step(reuse, tree)
        assert choice["chosen"] == c["id"] and choice["tied"] == 1 and choice["own_child"] is None
        for candidate in choice["candidates"]:
            got = candidate["scores"][scheme]
            assert (got["own"], got["traj"], got["score"]) == pytest.approx(expected[scheme][candidate["node"]], abs=0.005)
    assert choice["candidates"][0]["scores"]["scheme2"]["support_traj"] == pytest.approx(0.334 * 3 + 2)


def test_leave_one_out_takes_out_the_questions_own_visit(tmp_path):
    store = make_scored_store(tmp_path, {0: (PATH_A, True), 1: (PATH_A, True), 3: (PATH_B, False)})
    # Question 3 alone took the Base branch: without its own visit the branch is untried (prior 0.5).
    reuse, tree = scored_reuse(store, 3, "scheme1", values=bindings("3"))
    choice = scores_at_second_step(reuse, tree)
    scores = {c["node"]: (c["own"], c["scores"]["scheme1"]) for c in choice["candidates"]}
    own = next(s for mine, s in scores.values() if mine)
    other = next(s for mine, s in scores.values() if not mine)
    assert (own["own"], own["traj"], own["support_traj"]) == (0.5, 0.5, 0)
    assert other["score"] == pytest.approx((2 + 0.5) / 3)
    assert choice["chosen"] != choice["own_child"]
    # Question 0's own visit leaves one other correct visit on the Python branch.
    reuse, tree = scored_reuse(store, 0, "scheme2", values=bindings("0"))
    choice = scores_at_second_step(reuse, tree)
    mine = next(c["scores"]["scheme2"] for c in choice["candidates"] if c["own"])
    assert mine["support_own"] == pytest.approx(1) and mine["traj"] == pytest.approx(1.5 / 2)
    assert choice["chosen"] == choice["own_child"]
    json.dumps(reuse.to_dict())
    assert reuse.to_dict()["choice"] == "scheme2" and reuse.to_dict()["key"] == [["ADD"], ["MULTIPLY"]]


def test_ties_are_broken_by_the_seeded_generator(tmp_path):
    store = make_scored_store(tmp_path, {0: (PATH_A, True), 1: (PATH_B, True)})

    def chosen(run):
        reuse, tree = scored_reuse(store, 9, "scheme2", run=run)
        return scores_at_second_step(reuse, tree)

    assert chosen(1)["tied"] == 2
    assert chosen(1)["chosen"] == chosen(1)["chosen"]
    assert len({chosen(run)["chosen"] for run in range(1, 30)}) == 2


def test_uniform_choice_logs_candidates_and_scores_with_a_scored_store(tmp_path):
    store = make_scored_store(tmp_path, {0: (PATH_A, True), 1: (PATH_B, False)})
    reuse, tree = scored_reuse(store, 9, "uniform")
    choice = scores_at_second_step(reuse, tree)
    assert choice["mode"] == "uniform" and choice["tied"] is None
    assert all(set(c["scores"]) == {"scheme1", "scheme2"} for c in choice["candidates"])
    plain = make_store(tmp_path, {0: (PATH_A, True), 1: (PATH_B, False)})
    reuse, tree = reuse_for(plain, 9, "all")
    assert "scores" not in scores_at_second_step(reuse, tree)["candidates"][0]


def test_scored_choice_needs_a_scored_store(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True)})
    with pytest.raises(ValueError, match="scored store"):
        TreeReuse(store, "gameof24/9", "all", 1, choice="scheme1")
    with pytest.raises(ValueError, match="choice must be"):
        TreeReuse(store, "gameof24/9", "all", 1, choice="best")
    with pytest.raises(ValueError, match="bindings"):
        score_store(build_store("C0", [], bindings=True), [])


def test_score_store_script_writes_the_scored_store_and_q_star(tmp_path, monkeypatch, capsys):
    for task in ("aime24", "amc23", "gameof24"):
        make_baseline(tmp_path, task, 4)
        for i in range(4):
            path = tmp_path / task / "results" / "C0" / f"output_{i}.json"
            output = json.loads(path.read_text())
            output.update(query="Use [1, 2, 3, 4] to make 24.", answer="5",
                          # the integer scorers read the tag, the GameOf24 scorer the "Answer:" section after it
                          direct_output="<answer>5</answer> Answer: (1+2+3)*4" if i % 2 else "<answer>6</answer> Answer: 1+2+3+4")
            path.write_text(json.dumps(output))
    store_script = load_build_store(monkeypatch, tmp_path)
    monkeypatch.setattr(sys, "argv", ["build_store.py", "--label", "C0"])
    store_script.main()
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test", "tree_reuse", "score_store.py")
    spec = importlib.util.spec_from_file_location("score_store_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "TEST_DIR", str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["score_store.py", "--label", "C0"])
    module.main()
    folder = tmp_path / "tree_reuse" / "C0"
    store = TreeStore(str(folder / "store_scored.json"))
    assert store.scored and not TreeStore(str(folder / "store.json")).scored
    # Offline correctness, not the judge's (the judge marked i % 3 == 0 correct).
    assert [store.questions[f"gameof24/{i}"]["offline_correct"] for i in range(4)] == [False, True, False, True]
    q_star = json.loads((folder / "comparison_set.json").read_text())["questions"]
    assert len(q_star) == 12  # paths A and B part after their shared first step
    assert "comparison set Q*: 4" in capsys.readouterr().out
    with pytest.raises(SystemExit):  # does not overwrite
        module.main()


# benchmark_options.sh


def parse_options(args):
    script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "test", "benchmark_options.sh")
    command = (f"set -euo pipefail; source '{script}'; "
               'if parse_benchmark_options "$@"; then echo "OK ${BENCHMARK_OPTIONS[*]}"; else echo "ERROR $BENCHMARK_OPTIONS_ERROR"; fi')
    import subprocess
    return subprocess.run(["bash", "-c", command, "_", "--planner-temperature", "0", "--planner-frequency-penalty", "0",
                           "--max-tokens", "8", *args], capture_output=True, text=True, check=True).stdout.strip()


def test_benchmark_options_check_reuse_bindings_against_the_store(tmp_path):
    with_bindings, without = tmp_path / "store_bindings.json", tmp_path / "store.json"
    with_bindings.write_text(json.dumps(build_store("C0", [], bindings=True), indent=1))
    without.write_text(json.dumps(build_store("C0", []), indent=1))
    reuse = ["--reuse-experiment", "all", "--reuse-run", "1"]
    assert parse_options(["--tree-store", str(without), *reuse]).endswith("--reuse-bindings no")
    assert parse_options(["--tree-store", str(with_bindings), *reuse, "--reuse-bindings", "yes"]).endswith("--reuse-bindings yes")
    assert parse_options(["--tree-store", str(with_bindings), *reuse]).startswith("ERROR --reuse-bindings no does not match")
    assert parse_options(["--tree-store", str(without), *reuse, "--reuse-bindings", "yes"]).startswith("ERROR")
    assert parse_options(["--reuse-bindings", "yes"]) == "ERROR --reuse-bindings needs --tree-store."
    assert parse_options(["--tree-store", str(without), "--reuse-experiment", "both", "--reuse-run", "1"]).startswith("ERROR")


def test_benchmark_options_check_reuse_choice(tmp_path):
    plain, scored = tmp_path / "store.json", tmp_path / "store_scored.json"
    plain.write_text(json.dumps(build_store("C0", []), indent=1))
    scored.write_text(json.dumps(score_store(build_store("C0", []), []), indent=1))
    reuse = ["--reuse-experiment", "all", "--reuse-run", "1"]
    assert "--reuse-choice uniform --reuse-bindings no" in parse_options(["--tree-store", str(plain), *reuse])
    assert "--reuse-choice scheme2" in parse_options(["--tree-store", str(scored), *reuse, "--reuse-choice", "scheme2"])
    assert parse_options(["--tree-store", str(plain), *reuse, "--reuse-choice", "scheme1"]).startswith(
        "ERROR --reuse-choice scheme1 needs a scored store")
    assert parse_options(["--tree-store", str(plain), *reuse, "--reuse-choice", "best"]).startswith("ERROR")
    assert parse_options(["--reuse-choice", "scheme1"]) == "ERROR --reuse-choice needs --tree-store."


# Backtracking

SEARCH = "Ground_Google_Search_Tool"
# Both operations at once with the general tool: a second child of the root.
PATH_D = (([0, 1], BASE),)
# The first step of A and B, then a third tool for the second operation.
PATH_E = (([0], PYTHON), ([1], SEARCH))


def backtracking_reuse(store, index=9, choice="uniform", run=1, backtrack=True):
    reuse = TreeReuse(store, f"gameof24/{index}", "all", run, choice=choice, backtrack=backtrack)
    query = build(values=bindings("7", "1", "4"))
    reuse.start(query)
    return reuse, AbstractionTree(query)


def fail(reuse, tree, step, tools=TOOLS, trigger=TOOL_ERROR):
    """Take the next forced step, which binds nothing and fails."""
    node = take(reuse, tree, step, value=False, tools=tools)
    reuse.failed(step, trigger, "boom")
    return node


def test_tool_error_tells_failed_calls_from_tool_text_that_mentions_errors():
    assert tool_error([{"error": "name 'Fraction' is not defined"}]) == "error: name 'Fraction' is not defined"
    assert tool_error(["Execution timed out after 120 seconds"]) == "Execution timed out after 120 seconds"
    assert tool_error("Error in execute_tool_command: closing parenthesis").startswith("Error in execute_tool_command")
    assert tool_error("No result was generated because the tool was not found.").startswith("No result")
    assert tool_error([]).startswith("no tool result")
    assert tool_error(None) == "no tool result"
    assert tool_error([{"execution_code": "x", "printed_output": "24", "variables": {}}]) is None
    assert tool_error(["The proposed logic is incorrect. Error 1: ..."]) is None  # a generator's own text
    assert tool_error([{"error": "boom"}, "24"]) is None  # one block worked


def test_step_failure_checks_the_tool_then_the_verifier_then_the_bound_outputs():
    assert step_failure([{"error": "x"}], [], ["VAL_3"], {})[0] == TOOL_ERROR
    assert step_failure(["24"], None, ["VAL_3"], {})[0] == VERIFIER_NO_VALUES
    assert step_failure(["24"], [], ["VAL_3"], {})[0] == NOTHING_BOUND
    assert step_failure(["24"], [], ["VAL_3", "VAL_5"], {"VAL_3": "8"}) is None  # partial resolution
    assert step_failure(["24"], [], [], {}) is None


def test_a_failed_step_backtracks_to_a_sibling_and_is_abandoned(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True)})
    reuse, tree = backtracking_reuse(store)
    first = take(reuse, tree, 1)
    failed = fail(reuse, tree, 2)
    sibling = take(reuse, tree, 3)
    assert sibling["parent"] == first["id"] and sibling["id"] != failed["id"]
    entry = reuse.backtracks[0]
    assert entry["trigger"] == TOOL_ERROR and entry["action"] == "switched"
    assert entry["from"] == failed["id"] and entry["to"] == first["id"] and entry["levels"] == 1
    assert entry["abandoned"] == [2] and entry["chosen"] == sibling["id"]
    steps = reuse.to_dict()["steps"]
    assert [s["abandoned_by"] for s in steps] == [None, 0, None]
    assert [s["backtrack"] for s in steps] == [None, None, 0]
    assert steps[1]["failure"]["trigger"] == TOOL_ERROR
    assert reuse.to_dict()["abandoned_steps"] == 1
    # The sibling fails too: no untried child anywhere, so the walk goes on from the failed node (a leaf).
    reuse.failed(3, NOTHING_BOUND, "none bound")
    assert reuse.next_node(tree, TOOLS, 4) is None
    assert reuse.backtracks[1]["action"] == "continued" and reuse.end["reason"] == END_OF_TREE


def test_backtracking_goes_up_until_a_node_has_an_untried_usable_child(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True), 3: (PATH_D, True)})
    reuse, tree = backtracking_reuse(store)
    first = take(reuse, tree, 1, tools=[PYTHON])  # only the [0] child is usable here
    fail(reuse, tree, 2, tools=[PYTHON])  # A's second step
    second = fail(reuse, tree, 3)  # B's second step, the sibling
    assert second["tool"] == BASE and reuse.backtracks[0]["levels"] == 1
    other = reuse.next_node(tree, TOOLS, 4)  # [0] has nothing left: back to the root, D
    # Values bound on the branch being abandoned stay (no rollback).
    assert tree.env.values.get(tree.env.operations[0]["output"]) == "v1"
    tree.add_goal({"op_refs": other["op_refs"]}, 4)
    reuse.forced(4, other)
    assert other["op_refs"] == [0, 1] and other["parent"] == ROOT
    entry = reuse.backtracks[1]
    assert entry["from"] == second["id"] and entry["to"] == ROOT and entry["levels"] == 2
    assert entry["abandoned"] == [1, 3]  # step 2 was already abandoned by the first backtrack
    assert [s["abandoned_by"] for s in reuse.steps] == [1, 0, 1, None]
    assert reuse.to_dict()["own_prefix"] == 0 and first["id"] in reuse.tried[ROOT]


def test_no_usable_child_backtracks_or_ends_with_backtrack_exhausted(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True), 3: (PATH_D, True)})
    reuse, tree = backtracking_reuse(store)
    first = take(reuse, tree, 1, value=False, tools=[PYTHON])  # nothing bound: [0]'s children are not ready
    other = take(reuse, tree, 2)
    assert other["op_refs"] == [0, 1]
    entry = reuse.backtracks[0]
    assert entry["trigger"] == NO_USABLE_CHILD and entry["from"] == first["id"] and entry["to"] == ROOT
    assert entry["detail"].startswith(NOT_READY) and entry["abandoned"] == [1]

    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True)})
    reuse, tree = backtracking_reuse(store)
    take(reuse, tree, 1, value=False)
    assert reuse.next_node(tree, TOOLS, 2) is None
    record = reuse.to_dict()
    assert record["end"]["reason"] == BACKTRACK_EXHAUSTED and record["end"]["cause"] == NOT_READY
    assert record["backtracks"][0]["action"] == "left tree" and record["state"] == "left tree"


def test_until_the_first_switch_backtracking_makes_the_same_choices(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True), 3: (PATH_C, True)})

    def walk(run, backtrack):
        reuse, tree = backtracking_reuse(store, run=run, backtrack=backtrack)
        nodes = [take(reuse, tree, step) for step in (1, 2, 3)]
        return [n["id"] if n else None for n in nodes], reuse

    for run in range(1, 20):
        with_bt, reuse = walk(run, True)
        assert with_bt == walk(run, False)[0]
        assert reuse.backtracks == []
    scored = make_scored_store(tmp_path, {0: (PATH_A, True), 1: (PATH_B, False), 3: (PATH_C, True)})
    for choice in ("scheme1", "scheme2"):
        a, _ = backtracking_reuse(scored, choice=choice)
        b, _ = backtracking_reuse(scored, choice=choice, backtrack=False)
        assert a.next_node(_, TOOLS, 1)["id"] == b.next_node(_, TOOLS, 1)["id"]


def test_without_backtracking_a_failure_changes_nothing(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True)})
    reuse, tree = backtracking_reuse(store, backtrack=False)
    take(reuse, tree, 1)
    failed = fail(reuse, tree, 2)
    assert reuse.next_node(tree, TOOLS, 3) is None and reuse.end["reason"] == END_OF_TREE
    assert "failure" not in reuse.steps[1] and "abandoned_by" not in reuse.steps[1]
    assert reuse.to_dict()["backtracks"] == [] and reuse.current == failed["id"]


def test_a_backtrack_takes_the_highest_scoring_untried_child(tmp_path):
    store = make_scored_store(tmp_path, {0: (PATH_A, True), 1: (PATH_B, True), 2: (PATH_E, False),
                                         3: (PATH_E, False)})
    for run in range(1, 6):
        reuse, tree = backtracking_reuse(store, choice="scheme1", run=run)
        take(reuse, tree, 1)
        failed = fail(reuse, tree, 2)
        assert failed["tool"] in (PYTHON, BASE)  # E's branch scores lower
        alternative = take(reuse, tree, 3)
        assert alternative["tool"] in (PYTHON, BASE) and alternative["id"] != failed["id"]
        choice = reuse.steps[-1]["choice"]
        assert {c["node"] for c in choice["candidates"]} == {alternative["id"], next(
            c["id"] for c in store.tree(reuse.fingerprint)["nodes"].values() if c.get("tool") == SEARCH)}


def test_step_triggers_finds_failures_and_dead_ends_with_and_without_backtracking(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True)})
    reuse, tree = backtracking_reuse(store, backtrack=False)
    take(reuse, tree, 1, value=False)
    reuse.next_node(tree, TOOLS, 2)  # not ready: reuse ends
    output = {"tree_reuse": reuse.to_dict(), "abstraction_tree": tree.to_dict(), "tool_result_1": [{"error": "x"}],
              "verifier_1_response": json.dumps({"analysis": "a", "conclusion": "CONTINUE", "output_values": []})}
    found = step_triggers(json.loads(json.dumps(output)))
    assert [(t["step"], t["trigger"]) for t in found] == [(1, TOOL_ERROR), (2, NO_USABLE_CHILD)]
    output["tool_result_1"] = ["8"]
    assert [t["trigger"] for t in step_triggers(json.loads(json.dumps(output)))] == [NOTHING_BOUND, NO_USABLE_CHILD]
    output["verifier_1_response"] = '{"analysis": "cut off at the lim'
    assert step_triggers(json.loads(json.dumps(output)))[0]["trigger"] == VERIFIER_NO_VALUES

    reuse, tree = backtracking_reuse(store)
    take(reuse, tree, 1, value=False)
    reuse.next_node(tree, TOOLS, 2)
    output = {"tree_reuse": reuse.to_dict(), "abstraction_tree": tree.to_dict(), "tool_result_1": ["8"]}
    assert [(t["step"], t["trigger"]) for t in step_triggers(json.loads(json.dumps(output)))] == [
        (1, NOTHING_BOUND), (2, NO_USABLE_CHILD)]


def test_path_from_output_leaves_out_abandoned_steps(tmp_path):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True)})
    output = output_of(steps=(([0], PYTHON), ([1], PYTHON), ([1], BASE)))
    output["tree_reuse"] = {"steps": [{"step": 1, "how": "forced", "abandoned_by": None},
                                      {"step": 2, "how": "forced", "abandoned_by": 0},
                                      {"step": 3, "how": "forced", "abandoned_by": None}]}
    path, _, _ = path_from_output(output)
    assert [(p["step"], p["tool"]) for p in path] == [(1, PYTHON), (3, BASE)]


def test_planner_backtracks_after_a_failed_forced_step(tmp_path, planner_module):
    store = make_store(tmp_path, {0: (PATH_A, True), 2: (PATH_B, True)})
    planner = make_planner(planner_module, TreeReuse(store, "gameof24/9", "all", 1, backtrack=True))
    json_data = {}
    analysis = planner.analyze_query("q", None, json_data)
    outcomes = {1: (["8"], "8"), 2: ([{"error": "boom"}], None), 3: (["32"], "32")}
    tools = []
    for step in (1, 2, 3):
        next_step = planner.generate_next_step("q", None, analysis, Memory(), step, 10, json_data)
        tools.append(next_step.tool_name)
        requested = [var for var, _ in planner.output_requests()]
        result, value = outcomes[step]
        planner.apply_output_values(step, [(var, value) for var in requested] if value else [], json_data)
        planner.record_step_outcome(step, result, [{"variable": v, "value": value} for v in requested] if value else [],
                                    json_data)
    assert planner.llm_engine.prompts == []  # every step forced
    assert tools[0] == PYTHON and {tools[1], tools[2]} == {PYTHON, BASE}
    record = json_data["tree_reuse"]
    assert record["backtrack"] and record["backtracks"][0]["action"] == "switched"
    assert record["steps"][1]["failure"] == {"trigger": TOOL_ERROR, "detail": "error: boom"}
    assert "after backtracking 1 level(s)" in json_data["action_predictor_3_response"]


def planner_calls_in_order(path):
    """Names of the self.planner methods each solve loop calls, statement by statement."""
    calls = []
    for node in ast.walk(ast.parse(open(path).read())):
        for body in (getattr(node, "body", None), getattr(node, "orelse", None)):
            if not isinstance(body, list):
                continue
            names = []
            for stmt in body:
                call = getattr(stmt, "value", None)
                func = getattr(call, "func", None) if isinstance(call, ast.Call) else None
                owner = getattr(func, "value", None)
                if (isinstance(func, ast.Attribute) and isinstance(owner, ast.Attribute)
                        and owner.attr == "planner"):
                    names.append(func.attr)
                else:
                    names.append(None)
            calls.append(names)
    return calls


@pytest.mark.parametrize("loop", ["test/solve.py", "agentflow/agentflow/solver.py"])
def test_every_solve_loop_reports_the_step_outcome_after_binding_outputs(loop):
    # The benchmarks run test/solve.py's own loop; the first backtracking runs had no failure
    # recorded because only agentflow/solver.py reported the outcome of a step.
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    blocks = [names for names in planner_calls_in_order(os.path.join(root, loop)) if "apply_output_values" in names]
    assert blocks, f"{loop} binds no outputs"
    for names in blocks:
        i = names.index("apply_output_values")
        assert names[i + 1:i + 2] == ["record_step_outcome"], f"{loop}: record_step_outcome must follow apply_output_values"


def test_benchmark_options_check_reuse_backtrack(tmp_path):
    plain = tmp_path / "store.json"
    plain.write_text(json.dumps(build_store("C0", []), indent=1))
    reuse = ["--tree-store", str(plain), "--reuse-experiment", "all", "--reuse-run", "1"]
    assert "--reuse-backtrack no" in parse_options(reuse)
    assert "--reuse-backtrack yes" in parse_options([*reuse, "--reuse-backtrack", "yes"])
    assert parse_options([*reuse, "--reuse-backtrack", "maybe"]).startswith("ERROR")
    assert parse_options(["--reuse-backtrack", "yes"]) == "ERROR --reuse-backtrack needs --tree-store."
