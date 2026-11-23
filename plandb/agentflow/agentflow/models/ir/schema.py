"""Pydantic schemas for the abstraction IR.

The id patterns only constrain the JSON schema handed to the LLM (guided decoding / structured
outputs). Validation accepts any string there so that type errors surface as deterministic IR
error codes from `validation.py` instead of generic pydantic errors.

Variables are not declared: a variable's type is implied by its id prefix (ENT, VAL, REL, FUNC).
"""

from typing import Annotated, Dict, List, Literal, Type, Union

from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema

from agentflow.models.ir.vocabulary import MAX_LIST_ITEMS, OPERAND_TYPES, Operation, VariableType, id_pattern


def _ref(*types: VariableType):
    return Annotated[str, WithJsonSchema({"type": "string", "pattern": id_pattern(types)})]


AnyRef = _ref(*VariableType)
OperandRef = _ref(*OPERAND_TYPES)
RelationRef = _ref(VariableType.RELATION)
FunctionRef = _ref(VariableType.FUNCTION)
# Rendered as "maxItems", so guided decoding cannot run away in a list (ENT_1, ENT_2, ... ENT_500).
OperandList = Annotated[List[OperandRef], Field(max_length=MAX_LIST_ITEMS)]


class IRModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Fact(IRModel):
    predicate: RelationRef
    arguments: OperandList


class Resolve(IRModel):
    """ιx. φ₁ ∧ … ∧ φₙ: the output is the unknown that makes every constraint fact hold."""

    operation: Literal["RESOLVE"]
    constraints: List[Fact]
    output: OperandRef


class Compute(IRModel):
    """y = f(inputs)."""

    operation: Literal["COMPUTE"]
    function: FunctionRef
    inputs: OperandList
    output: OperandRef


# A plain Union (rendered as JSON-schema anyOf) rather than a pydantic discriminated union,
# because OpenAI strict structured outputs reject oneOf.
AbstractOperation = Union[Resolve, Compute]


class AbstractGoal(IRModel):
    """The abstract query operations (by index) that the planner's plain-text sub-goal covers."""

    op_refs: Annotated[List[Annotated[int, Field(ge=0)]], Field(max_length=MAX_LIST_ITEMS)]

OPERATION_MODELS: Dict[str, Type[IRModel]] = {
    Operation.RESOLVE.value: Resolve,
    Operation.COMPUTE.value: Compute,
}


class AbstractQuery(IRModel):
    operations: List[AbstractOperation]
    targets: List[OperandRef]


# One runtime binding B[variable] = value. Bindings are lists of these rather than a JSON object
# keyed by variable id because strict structured outputs forbid free-form keys.
class Binding(IRModel):
    variable: AnyRef
    value: str
