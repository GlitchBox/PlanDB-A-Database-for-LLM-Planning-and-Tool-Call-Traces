import copy
import json

import pytest

from agentflow.models.formatters import (
    MemoryVerification,
    MemoryVerificationWithOutputs,
    NextStep,
    NextStepPlain,
    QueryAnalysis,
)
from agentflow.models.ir import (
    AbstractionTree,
    IRErrorCode,
    RuntimeBindings,
    build_goal_abstraction,
    build_query_abstraction,
    serialize_ir,
)

TOOLS = ["Base_Generator_Tool", "Google_Search_Tool", "Python_Coder_Tool", "Wikipedia_Search_Tool"]


def resolve(output, *facts):
    return {
        "operation": "RESOLVE",
        "constraints": [{"predicate": rel, "arguments": list(args)} for rel, *args in facts],
        "output": output,
    }


def compute(function, inputs, output):
    return {"operation": "COMPUTE", "function": function, "inputs": list(inputs), "output": output}


# "In which city was the author of The Glass Orchard born?"
AUTHOR_QUERY = {
    "operations": [resolve("ENT_2", ("REL_1", "ENT_2", "ENT_1")), resolve("ENT_3", ("REL_2", "ENT_2", "ENT_3"))],
    "targets": ["ENT_3"],
}
AUTHOR_BINDINGS = [
    {"variable": "ENT_1", "value": "The Glass Orchard"},
    {"variable": "REL_1", "value": "AUTHOR_OF"},
    {"variable": "REL_2", "value": "BORN_IN"},
]


# Canonical ids are numbered by first occurrence, so the author (first argument) becomes ENT_1.
CANONICAL_AUTHOR_QUERY = {
    "operations": [resolve("ENT_1", ("REL_1", "ENT_1", "ENT_2")), resolve("ENT_3", ("REL_2", "ENT_1", "ENT_3"))],
    "targets": ["ENT_3"],
}
AUTHOR_OPS = CANONICAL_AUTHOR_QUERY["operations"]


def build(query, bindings, tools=("Google_Search_Tool",)):
    return build_query_abstraction(query, bindings, list(tools), TOOLS)


def codes(result):
    return [e.code for e in result.errors]


# ---------------------------------------------------------------------------
# Query abstraction: canonical form
# ---------------------------------------------------------------------------

def test_author_query_canonical_form():
    result = build(AUTHOR_QUERY, AUTHOR_BINDINGS, ["Wikipedia_Search_Tool", "Google_Search_Tool"])
    assert result.valid, result.errors
    assert result.abstract_query == CANONICAL_AUTHOR_QUERY
    assert result.initial_bindings == {"ENT_2": "The Glass Orchard", "REL_1": "AUTHOR_OF", "REL_2": "BORN_IN"}
    assert result.normalized_tools == ["Google_Search_Tool", "Wikipedia_Search_Tool"]
    assert "Glass" not in result.serialized and "AUTHOR_OF" not in result.serialized


def test_variable_types_come_from_prefixes_without_declarations():
    query = {"operations": [compute("FUNC_1", ["VAL_1", "VAL_2"], "VAL_3")], "targets": ["VAL_3"]}
    bindings = [{"variable": "VAL_1", "value": "7"}, {"variable": "VAL_2", "value": "13"},
                {"variable": "FUNC_1", "value": "mod power"}]
    result = build(query, bindings)
    assert result.valid, result.errors
    assert result.initial_bindings["FUNC_1"] == "MOD_POWER"
    env = RuntimeBindings.from_query_abstraction(result)
    assert env.to_dict()["variables"] == {"VAL_1": "VALUE", "VAL_2": "VALUE", "VAL_3": "VALUE", "FUNC_1": "FUNCTION"}


def test_canonical_form_is_invariant_to_names_and_list_order():
    renamed = {
        "operations": [resolve("ENT_9", ("REL_7", "ENT_5", "ENT_9")), resolve("ENT_5", ("REL_3", "ENT_5", "ENT_4"))],
        "targets": ["ENT_9"],
    }
    bindings = [
        {"variable": "REL_7", "value": "born in"},
        {"variable": "REL_3", "value": "author of"},
        {"variable": "ENT_4", "value": " The Glass Orchard "},
    ]
    a = build(AUTHOR_QUERY, AUTHOR_BINDINGS, ["Google_Search_Tool", "Wikipedia_Search_Tool"])
    b = build(renamed, bindings, ["wikipedia search tool", "Google_Search_Tool", "Google_Search_Tool"])
    assert a.valid and b.valid, (a.errors, b.errors)
    assert a.serialized == b.serialized
    assert a.fingerprint == b.fingerprint
    assert b.initial_bindings == a.initial_bindings
    assert b.variable_renaming == {"ENT_5": "ENT_1", "ENT_4": "ENT_2", "ENT_9": "ENT_3", "REL_3": "REL_1", "REL_7": "REL_2"}


def test_unordered_constraints_are_canonicalized_but_arguments_are_not():
    def query(*facts):
        return {"operations": [resolve("ENT_1", *facts)], "targets": ["ENT_1"]}

    height = ("REL_1", "ENT_1", "VAL_1")
    located = ("REL_2", "ENT_1", "ENT_2")
    located_swapped = ("REL_2", "ENT_2", "ENT_1")
    bindings = [
        {"variable": "ENT_2", "value": "Chicago"},
        {"variable": "REL_1", "value": "HEIGHT"},
        {"variable": "REL_2", "value": "LOCATED_IN"},
        {"variable": "VAL_1", "value": "maximum"},
    ]
    a = build(query(height, located), bindings)
    b = build(query(located, height), bindings)
    c = build(query(height, located_swapped), bindings)
    assert a.valid and b.valid and c.valid, (a.errors, b.errors, c.errors)
    assert a.serialized == b.serialized
    assert a.serialized != c.serialized


RIVER_QUERY = {
    # "Which river is longer, the Danube or the Rhine?"
    "operations": [
        compute("FUNC_1", ["ENT_2", "VAL_2", "ENT_1", "VAL_1"], "ENT_3"),
        resolve("VAL_2", ("REL_1", "ENT_2", "VAL_2")),
        resolve("VAL_1", ("REL_1", "ENT_1", "VAL_1")),
    ],
    "targets": ["ENT_3"],
}
RIVER_BINDINGS = [
    {"variable": "FUNC_1", "value": "longer of"},
    {"variable": "REL_1", "value": "length of"},
    {"variable": "ENT_1", "value": "Rhine"},
    {"variable": "ENT_2", "value": "Danube"},
]


def test_independent_operations_are_topologically_ordered_with_deterministic_ties():
    result = build(RIVER_QUERY, RIVER_BINDINGS)
    assert result.valid, result.errors
    ops = result.abstract_query["operations"]
    assert [op["operation"] for op in ops] == ["RESOLVE", "RESOLVE", "COMPUTE"]
    assert ops[2]["inputs"] == ["ENT_1", "VAL_1", "ENT_2", "VAL_2"]
    assert ops[2]["output"] == "ENT_3" and result.abstract_query["targets"] == ["ENT_3"]
    # COMPUTE inputs keep their positions: "Danube" was the first argument.
    assert result.initial_bindings[ops[2]["inputs"][0]] == "Danube"


MULTI_HOP_QUERY = {
    # Height difference between the tallest building in the birthplace city of ENT_2 and ENT_5,
    # and whether it exceeds VAL_4.
    "operations": [
        resolve("ENT_1", ("REL_1", "ENT_2", "ENT_1")),
        resolve("ENT_3", ("REL_2", "ENT_3", "ENT_1"), ("REL_3", "ENT_3", "VAL_1")),
        resolve("VAL_2", ("REL_3", "ENT_3", "VAL_2")),
        resolve("VAL_3", ("REL_3", "ENT_5", "VAL_3")),
        compute("FUNC_1", ["VAL_2", "VAL_3"], "VAL_4"),
        compute("FUNC_2", ["VAL_4", "VAL_5"], "VAL_6"),
    ],
    "targets": ["VAL_4", "VAL_6"],
}
MULTI_HOP_BINDINGS = [
    {"variable": "ENT_2", "value": "Frank Lloyd Wright"},
    {"variable": "ENT_5", "value": "Eiffel Tower"},
    {"variable": "REL_1", "value": "BIRTHPLACE_OF"},
    {"variable": "REL_2", "value": "LOCATED_IN"},
    {"variable": "REL_3", "value": "HEIGHT"},
    {"variable": "VAL_1", "value": "maximum"},
    {"variable": "VAL_5", "value": "100 m"},
    {"variable": "FUNC_1", "value": "SUBTRACT"},
    {"variable": "FUNC_2", "value": "GREATER_THAN"},
]


def _scramble(query, bindings, rng):
    ids = sorted({v for op in query["operations"] for v in json.dumps(op).split('"') if v[:3] in ("ENT", "VAL", "REL", "FUN")})
    numbers = rng.sample(range(1, 100), len(ids))
    mapping = {old: f"{old.split('_')[0]}_{n}" for old, n in zip(ids, numbers)}
    text = json.dumps(query)
    for old in sorted(mapping, key=len, reverse=True):
        text = text.replace(f'"{old}"', f'"@{mapping[old]}"')
    scrambled = json.loads(text.replace('"@', '"'))
    rng.shuffle(scrambled["operations"])
    rng.shuffle(scrambled["targets"])
    for op in scrambled["operations"]:
        if "constraints" in op:
            rng.shuffle(op["constraints"])
    new_bindings = [{"variable": mapping[b["variable"]], "value": b["value"]} for b in bindings]
    rng.shuffle(new_bindings)
    return scrambled, new_bindings


def test_canonical_form_survives_random_renaming_and_shuffling():
    import random

    reference = build(MULTI_HOP_QUERY, MULTI_HOP_BINDINGS)
    assert reference.valid, reference.errors
    rng = random.Random(0)
    for _ in range(50):
        query, bindings = _scramble(MULTI_HOP_QUERY, MULTI_HOP_BINDINGS, rng)
        result = build(query, bindings)
        assert result.valid, result.errors
        assert result.fingerprint == reference.fingerprint
        assert result.initial_bindings == reference.initial_bindings


def test_serialization_ignores_key_order():
    a = compute("FUNC_1", ["VAL_1"], "VAL_2")
    b = dict(reversed(list(a.items())))
    assert serialize_ir(a) == serialize_ir(b) == json.dumps(a, sort_keys=True, separators=(",", ":"))


def test_relation_used_with_a_new_arity_becomes_a_new_relation():
    query = {
        "operations": [
            resolve("ENT_2", ("REL_1", "ENT_2", "ENT_1")),
            resolve("ENT_4", ("REL_1", "ENT_4", "ENT_3", "VAL_1")),
        ],
        "targets": ["ENT_2", "ENT_4"],
    }
    bindings = [
        {"variable": "ENT_1", "value": "Short Circuit"},
        {"variable": "ENT_3", "value": "Big Fish"},
        {"variable": "VAL_1", "value": "2003"},
        {"variable": "REL_1", "value": "DIRECTOR_OF"},
    ]
    result = build(query, bindings)
    assert result.valid, result.errors
    predicates = [op["constraints"][0]["predicate"] for op in result.abstract_query["operations"]]
    assert len(set(predicates)) == 2
    assert {result.initial_bindings[p] for p in predicates} == {"DIRECTOR_OF"}
    assert any("3 arguments" in w for w in result.warnings)


def _prompt_examples():
    from agentflow.models.ir.prompts import QUERY_IR_INSTRUCTIONS

    lines = QUERY_IR_INSTRUCTIONS.split("Examples")[1].splitlines()
    for i, line in enumerate(lines):
        if line.startswith("abstract_query: "):
            question = lines[i - 1].split('"')[1]
            yield question, json.loads(line[len("abstract_query: "):]), json.loads(lines[i + 1][len("initial_bindings: "):])


def test_prompt_examples_are_valid_and_already_canonical():
    examples = list(_prompt_examples())
    assert len(examples) == 3
    for question, query, bindings in examples:
        result = build(query, bindings)
        assert result.valid, (question, result.errors)
        assert not result.warnings, (question, result.warnings)
        assert result.abstract_query == query, question
        assert all(old == new for old, new in result.variable_renaming.items()), question
        assert result.initial_bindings == {b["variable"]: b["value"] for b in bindings}, question


# ---------------------------------------------------------------------------
# Query abstraction: validation failures
# ---------------------------------------------------------------------------

def with_op(index, **changes):
    query = copy.deepcopy(AUTHOR_QUERY)
    query["operations"][index].update(changes)
    return query


def with_fact(index, **changes):
    query = copy.deepcopy(AUTHOR_QUERY)
    query["operations"][index]["constraints"][0].update(changes)
    return query


@pytest.mark.parametrize(
    "query, bindings, expected",
    [
        (with_op(0, operation="RESOLVE_RELATION"), AUTHOR_BINDINGS, IRErrorCode.UNKNOWN_OPERATION),
        (with_op(1, source="web"), AUTHOR_BINDINGS, IRErrorCode.SCHEMA_ERROR),
        (with_op(1, output="the city"), AUTHOR_BINDINGS, IRErrorCode.INVALID_VARIABLE),
        (with_fact(1, arguments=["ENT_2", "EVT_1"]), AUTHOR_BINDINGS, IRErrorCode.INVALID_VARIABLE),
        (with_fact(0, predicate="ENT_1"), AUTHOR_BINDINGS, IRErrorCode.TYPE_MISMATCH),
        (with_fact(0, arguments=["ENT_2", "REL_1"]), AUTHOR_BINDINGS, IRErrorCode.TYPE_MISMATCH),
        (with_fact(0, attribute="REL_1"), AUTHOR_BINDINGS, IRErrorCode.SCHEMA_ERROR),
        (with_op(0, output="ENT_4"), AUTHOR_BINDINGS, IRErrorCode.INVALID_OUTPUT),
        (with_op(0, output="REL_1"), AUTHOR_BINDINGS, IRErrorCode.INVALID_OUTPUT),
        ({**AUTHOR_QUERY, "variables": []}, AUTHOR_BINDINGS, IRErrorCode.SCHEMA_ERROR),
        (AUTHOR_QUERY, AUTHOR_BINDINGS[1:], IRErrorCode.INVALID_BINDING),
        # The id-valued label is dropped, which leaves REL_1 unbound.
        (AUTHOR_QUERY, [{"variable": "REL_1", "value": "ENT_1"}] + AUTHOR_BINDINGS[::2], IRErrorCode.INVALID_BINDING),
        (with_fact(0, arguments=[f"ENT_{n}" for n in range(1, 12)]), AUTHOR_BINDINGS, IRErrorCode.SCHEMA_ERROR),
    ],
)
def test_query_validation_errors(query, bindings, expected):
    result = build(query, bindings)
    assert not result.valid
    assert result.abstract_query is None
    assert expected in codes(result), result.errors


@pytest.mark.parametrize(
    "extra, dropped",
    [
        ([{"variable": "ENT_2", "value": "Country"}], "query output ENT_2"),   # placeholder for an output
        ([{"variable": "ENT_3", "value": "Lisbon"}], "query output ENT_3"),    # guessed answer
        ([{"variable": "ENT_9", "value": "Lisbon"}], "does not use"),
        ([{"variable": "ENT_1", "value": "   "}], "empty value"),
        ([{"variable": "ENT_1", "value": "book ENT_3"}], "variable ids"),
        ([{"variable": "ENT_1", "value": "The Silver Orchard"}], "second value"),
        ([{"variable": "ENT_1"}], "malformed"),
    ],
)
def test_bad_query_bindings_are_dropped_with_a_warning(extra, dropped):
    reference = build(AUTHOR_QUERY, AUTHOR_BINDINGS)
    result = build(AUTHOR_QUERY, AUTHOR_BINDINGS + extra)
    assert result.valid, result.errors
    assert result.initial_bindings == reference.initial_bindings
    assert result.fingerprint == reference.fingerprint
    assert any(dropped in w for w in result.warnings), result.warnings


def test_swapped_resolve_output_is_repaired():
    # "Which receptor does maraviroc act on?" with the given marked as the output.
    query = {"operations": [resolve("ENT_1", ("REL_1", "ENT_1", "ENT_2"))], "targets": ["ENT_1"]}
    bindings = [{"variable": "ENT_1", "value": "maraviroc"}, {"variable": "REL_1", "value": "AFFECTS_RECEPTOR"}]
    result = build(query, bindings)
    assert result.valid, result.errors
    assert result.abstract_query == {"operations": [resolve("ENT_2", ("REL_1", "ENT_1", "ENT_2"))], "targets": ["ENT_2"]}
    assert result.initial_bindings == {"ENT_1": "maraviroc", "REL_1": "AFFECTS_RECEPTOR"}
    assert any("swapped the RESOLVE output from ENT_1 to ENT_2" in w for w in result.warnings)


def test_output_is_not_swapped_unless_exactly_one_argument_is_unknown():
    query = {"operations": [resolve("ENT_1", ("REL_1", "ENT_1", "ENT_2", "ENT_3"))], "targets": ["ENT_1"]}
    bindings = [{"variable": "ENT_1", "value": "maraviroc"}, {"variable": "REL_1", "value": "AFFECTS"}]
    assert codes(build(query, bindings)) == [IRErrorCode.INVALID_BINDING] * 2


def test_unknown_compute_inputs_are_dropped():
    # Math unknowns listed as inputs, and leftovers of a capped runaway list.
    query = {"operations": [compute("FUNC_1", ["VAL_1", "VAL_2", "VAL_3", "VAL_4"], "VAL_5")], "targets": ["VAL_5"]}
    bindings = [{"variable": "VAL_1", "value": "300"}, {"variable": "VAL_2", "value": "6000000"},
                {"variable": "FUNC_1", "value": "COUNT_TRIPLES"}]
    result = build(query, bindings)
    assert result.valid, result.errors
    assert result.abstract_query["operations"][0]["inputs"] == ["VAL_1", "VAL_2"]
    assert any("dropped VAL_3, VAL_4 from the COMPUTE inputs" in w for w in result.warnings)


def test_compute_inputs_that_are_produced_or_bound_to_symbols_are_kept():
    query = {"operations": [resolve("VAL_1", ("REL_1", "ENT_1", "VAL_1")), compute("FUNC_1", ["VAL_1", "VAL_2"], "VAL_3")],
             "targets": ["VAL_3"]}
    bindings = [{"variable": "ENT_1", "value": "Danube"}, {"variable": "REL_1", "value": "LENGTH_OF"},
                {"variable": "VAL_2", "value": "x"}, {"variable": "FUNC_1", "value": "SOLVE"}]
    result = build(query, bindings)
    assert result.valid, result.errors
    assert not result.warnings


def test_compute_keeps_its_last_input():
    query = {"operations": [compute("FUNC_1", ["VAL_1"], "VAL_2")], "targets": ["VAL_2"]}
    assert codes(build(query, [{"variable": "FUNC_1", "value": "SOLVE"}])) == [IRErrorCode.INVALID_BINDING]


def test_list_lengths_are_capped():
    ten = [f"VAL_{n}" for n in range(1, 11)]
    at_cap = {"operations": [compute("FUNC_1", ten, "VAL_11")], "targets": ["VAL_11"]}
    bindings = [{"variable": v, "value": str(i)} for i, v in enumerate(ten)] + [{"variable": "FUNC_1", "value": "SUM"}]
    assert build(at_cap, bindings).valid
    over_cap = {"operations": [compute("FUNC_1", ten + ["VAL_12"], "VAL_11")], "targets": ["VAL_11"]}
    assert codes(build(over_cap, bindings + [{"variable": "VAL_12", "value": "11"}])) == [IRErrorCode.SCHEMA_ERROR]
    goal = build_goal_abstraction({"op_refs": list(range(11))}, RuntimeBindings())
    assert codes(goal) == [IRErrorCode.SCHEMA_ERROR]


def test_compute_output_must_not_be_an_input():
    query = {"operations": [compute("FUNC_1", ["VAL_1", "VAL_2"], "VAL_2")], "targets": ["VAL_2"]}
    result = build(query, [{"variable": "VAL_1", "value": "3"}, {"variable": "FUNC_1", "value": "SQUARE"}])
    assert IRErrorCode.INVALID_OUTPUT in codes(result)


def test_conflicting_producers_and_cycles_are_rejected():
    conflicting = copy.deepcopy(AUTHOR_QUERY)
    conflicting["operations"].append(resolve("ENT_3", ("REL_2", "ENT_1", "ENT_3")))
    assert IRErrorCode.INVALID_DEPENDENCY_GRAPH in codes(build(conflicting, AUTHOR_BINDINGS))

    cyclic = {
        "operations": [compute("FUNC_1", ["VAL_2"], "VAL_1"), compute("FUNC_1", ["VAL_1"], "VAL_2")],
        "targets": ["VAL_1"],
    }
    result = build(cyclic, [{"variable": "FUNC_1", "value": "NEGATE"}])
    assert IRErrorCode.INVALID_DEPENDENCY_GRAPH in codes(result)


def test_unresolved_target_without_producer_is_rejected():
    query = copy.deepcopy(AUTHOR_QUERY)
    query["targets"].append("VAL_2")
    assert IRErrorCode.INVALID_DEPENDENCY_GRAPH in codes(build(query, AUTHOR_BINDINGS))


def test_unknown_tools_invalidate_the_capability_signature_only():
    result = build(AUTHOR_QUERY, AUTHOR_BINDINGS, ["Google_Search_Tool", "Bing_Tool"])
    assert not result.valid
    assert codes(result) == [IRErrorCode.UNKNOWN_TOOL]
    assert result.abstract_query is not None
    assert result.fingerprint is None


def test_missing_or_prose_abstraction_is_reported():
    result = build_query_abstraction(None, None, None, TOOLS)
    assert not result.valid
    assert IRErrorCode.SCHEMA_ERROR in codes(result)
    result = build("Resolve X such that X has relation R to E", [])
    assert codes(result) == [IRErrorCode.SCHEMA_ERROR]


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------

def label_query(label):
    query = {"operations": [resolve("VAL_1", ("REL_1", "ENT_1", "VAL_1"))], "targets": ["VAL_1"]}
    bindings = [{"variable": "ENT_1", "value": "Oliver Reed"}, {"variable": "REL_1", "value": label}]
    return build(query, bindings)


@pytest.mark.parametrize("label", ["GOOGLE_SEARCH", "GROUND_GOOGLE_SEARCH", "Wikipedia search tool"])
def test_labels_naming_a_tool_are_rejected(label):
    result = build_query_abstraction(
        label_query(label).raw["abstract_query"], label_query(label).raw["initial_bindings"], [], TOOLS + ["Ground_Google_Search_Tool"]
    )
    assert codes(result) == [IRErrorCode.INVALID_LABEL], result.errors


@pytest.mark.parametrize(
    "label",
    ["NATIONALITY_OF", "COUNTRY_OF_CITIZENSHIP_OF", "NATIONALITY_OF_OLIVER_REED_S_CHARACTER", "PERFORMED_IN_2002", "SEARCH"],
)
def test_other_labels_are_accepted(label):
    result = label_query(label)
    assert result.valid, result.errors
    assert not result.warnings


# ---------------------------------------------------------------------------
# Abstract goals (op_refs) and the abstraction tree
# ---------------------------------------------------------------------------

def author_tree():
    query = build(AUTHOR_QUERY, AUTHOR_BINDINGS)
    assert query.valid, query.errors
    return AbstractionTree(query)


def test_goal_lists_a_ready_operation():
    tree = author_tree()
    goal = tree.add_goal({"op_refs": [0]}, 1)
    assert goal.valid, goal.errors
    assert goal.outputs == ["ENT_1"]
    assert goal.abstract_goal == {"operations": [AUTHOR_OPS[0]], "targets": ["ENT_1"]}
    assert goal.bindings == {"ENT_2": "The Glass Orchard", "REL_1": "AUTHOR_OF"}
    assert "Glass" not in goal.serialized
    assert tree.output_requests() == [("ENT_1", 'ENT_1, such that ENT_1 AUTHOR_OF "The Glass Orchard"')]


def test_goal_may_cover_a_connected_chain():
    tree = author_tree()
    goal = tree.add_goal({"op_refs": [1, 0, 1]}, 1)
    assert goal.valid, goal.errors
    assert goal.op_refs == [0, 1] and goal.outputs == ["ENT_1", "ENT_3"]
    assert goal.abstract_goal["operations"] == AUTHOR_OPS
    assert any("repeated" in w for w in goal.warnings)


def test_out_of_range_operations_are_dropped_with_a_warning():
    tree = author_tree()
    goal = tree.add_goal({"op_refs": [0, 2, 3]}, 1)  # there are 2 operations
    assert goal.valid, goal.errors
    assert goal.op_refs == [0] and tree.status == "active"
    assert any("dropped [2, 3], which name no query operation (there are 2)" in w for w in goal.warnings)


def test_verifier_values_resolve_outputs_and_make_operations_ready():
    tree = author_tree()
    tree.add_goal({"op_refs": [0]}, 1)
    bound, warnings = tree.apply_output_values([("ENT_1", "Lena Marsh"), ("ENT_3", "Lisbon")])
    assert bound == {"ENT_1": "Lena Marsh"}
    assert any("does not resolve" in w for w in warnings)
    assert tree.nodes[1].resolved == {"ENT_1": "Lena Marsh"}
    assert tree.add_goal({"op_refs": [1]}, 2).valid
    assert tree.output_requests() == [("ENT_3", 'ENT_3, such that "Lena Marsh" BORN_IN ENT_3')]


def test_missing_value_leaves_the_operation_ready_for_a_retry():
    tree = author_tree()
    tree.add_goal({"op_refs": [0]}, 1)
    assert tree.apply_output_values([("ENT_1", "  ")]) == ({}, ["dropped the empty value for ENT_1"])
    assert tree.add_goal({"op_refs": [0]}, 2).valid
    assert tree.status == "active"


def test_a_double_check_re_lists_a_resolved_operation():
    tree = author_tree()
    tree.add_goal({"op_refs": [0]}, 1)
    tree.apply_output_values([("ENT_1", "Lena Marsh")])
    check = tree.add_goal({"op_refs": [0]}, 2)  # "Confirm that Lena Marsh wrote The Glass Orchard"
    assert check.valid and tree.status == "active"
    assert tree.output_requests() == [
        ("ENT_1", 'ENT_1, such that ENT_1 AUTHOR_OF "The Glass Orchard" (current value: "Lena Marsh")')
    ]
    assert tree.apply_output_values([("ENT_1", "Lena Marsh")]) == ({"ENT_1": "Lena Marsh"}, [])


def test_corrected_value_clears_dependent_values():
    tree = author_tree()
    tree.add_goal({"op_refs": [0]}, 1)
    tree.apply_output_values([("ENT_1", "Lena Marsh")])
    tree.add_goal({"op_refs": [1]}, 2)
    tree.apply_output_values([("ENT_3", "Lisbon")])
    tree.add_goal({"op_refs": [0]}, 3)
    _, warnings = tree.apply_output_values([("ENT_1", "Mara Voss")])
    assert any("cleared the dependent values of ENT_3" in w for w in warnings)
    assert tree.env.values["ENT_1"] == "Mara Voss" and "ENT_3" not in tree.env.values


@pytest.mark.parametrize(
    "abstract, expected",
    [
        ({"op_refs": []}, IRErrorCode.INVALID_OP_REF),        # no query operation covers the step
        ({"op_refs": [5]}, IRErrorCode.INVALID_OP_REF),       # no such operation, and none remain
        ({"op_refs": [1]}, IRErrorCode.INVALID_OP_REF),       # not ready: ENT_1 is unknown
        ({"op_refs": [-1]}, IRErrorCode.SCHEMA_ERROR),
        ({"op_refs": "0"}, IRErrorCode.SCHEMA_ERROR),
        (AUTHOR_OPS[0], IRErrorCode.SCHEMA_ERROR),             # a free-form operation is no longer a goal
        (None, IRErrorCode.SCHEMA_ERROR),
    ],
)
def test_a_failed_goal_freezes_the_tree_and_keeps_its_nodes(abstract, expected):
    tree = author_tree()
    assert tree.add_goal({"op_refs": [0]}, 1).valid
    goal = tree.add_goal(abstract, 2)
    assert not goal.valid and expected in codes(goal), goal.errors
    assert tree.status == "frozen" and tree.frozen_at == 2 and list(tree.nodes) == [1]
    assert tree.add_goal({"op_refs": [0]}, 3) is None
    assert tree.output_requests() == []


def test_independent_operations_may_share_a_goal():
    # One search for both rivers' lengths covers two operations that share no variable.
    query = build(RIVER_QUERY, RIVER_BINDINGS)
    assert query.valid, query.errors
    tree = AbstractionTree(query)
    goal = tree.add_goal({"op_refs": [0, 1]}, 1)
    assert goal.valid, goal.errors
    assert [var for var, _ in tree.output_requests()] == ["VAL_1", "VAL_2"]


def test_no_tree_and_no_goals_without_a_valid_query():
    tree = AbstractionTree(build(AUTHOR_QUERY, AUTHOR_BINDINGS[1:]))
    assert tree.status == "none" and tree.reason == "query invalid"
    assert tree.add_goal({"op_refs": [0]}, 1) is None
    assert tree.output_requests() == [] and tree.apply_output_values([]) == ({}, [])


def test_goal_fingerprint_is_shared_by_queries_of_the_same_shape():
    other = build(AUTHOR_QUERY, [{"variable": "ENT_1", "value": "Winter Lines"},
                                 {"variable": "REL_1", "value": "WRITTEN_BY"}, {"variable": "REL_2", "value": "DIED_IN"}])
    a = author_tree().add_goal({"op_refs": [0]}, 1)
    b = AbstractionTree(other).add_goal({"op_refs": [0]}, 1)
    assert a.fingerprint == b.fingerprint and a.bindings != b.bindings


# ---------------------------------------------------------------------------
# Planner and verifier response formats
# ---------------------------------------------------------------------------

def test_invalid_abstraction_does_not_break_ordinary_next_step():
    raw = {
        "justification": "Need the author first.",
        "context": "None",
        "sub_goal": "Find the author of The Glass Orchard.",
        "tool_name": "Google_Search_Tool",
        "abstract_goal": {"operation": "FIND_ENTITY", "description": "the author"},
    }
    step = NextStep.model_validate_json(json.dumps(raw))
    assert step.sub_goal.startswith("Find the author")
    assert not build_goal_abstraction(step.abstract_goal, RuntimeBindings()).valid


def test_llm_facing_schemas_constrain_the_ir():
    goal_schema = json.dumps(NextStep.model_json_schema()).replace(" ", "")
    assert "op_refs" in goal_schema and '"maxItems":10' in goal_schema
    assert "binding_updates" not in goal_schema and '"const":"RESOLVE"' not in goal_schema
    assert "abstract_goal" not in json.dumps(NextStepPlain.model_json_schema())
    assert "output_values" in json.dumps(MemoryVerificationWithOutputs.model_json_schema())
    assert "output_values" not in json.dumps(MemoryVerification.model_json_schema())
    # The values are written before the stop decision.
    assert list(MemoryVerificationWithOutputs.model_json_schema()["properties"]) == ["analysis", "output_values", "stop_signal"]
    query_schema = QueryAnalysis.model_json_schema()
    assert query_schema["properties"]["relevant_tools"]["type"] == "string"
    assert query_schema["properties"]["normalized_tools"]["type"] == "array"
    assert "initial_bindings" in query_schema["required"]
    assert "variables" not in json.dumps(query_schema)
    assert json.dumps(query_schema).replace(" ", "").count('"maxItems":10') == 2  # fact arguments and COMPUTE inputs


def test_llm_facing_schemas_are_accepted_by_openai_strict_mode():
    parsing = pytest.importorskip("openai.lib._parsing._completions")
    for model in (QueryAnalysis, NextStep, NextStepPlain, MemoryVerificationWithOutputs):
        param = parsing.type_to_response_format_param(model)
        assert param["json_schema"]["strict"] is True


def test_raw_output_values_tell_an_empty_reply_from_dropped_values():
    pytest.importorskip("PIL")
    from agentflow.models.verifier import Verifier

    def reply(values):
        return MemoryVerificationWithOutputs(analysis="", output_values=values, stop_signal=False)

    assert Verifier.raw_output_values(reply([])) == []
    malformed = [{"variable": "VAL_4", "value": 27}]  # not a string: dropped by extract_output_values
    assert Verifier.raw_output_values(reply(malformed)) == malformed
    assert Verifier.extract_output_values(reply(malformed)) == []
    assert Verifier.raw_output_values('{"analysis": "", "stop_signal": true}') is None
    assert Verifier.raw_output_values("Conclusion: STOP") is None
