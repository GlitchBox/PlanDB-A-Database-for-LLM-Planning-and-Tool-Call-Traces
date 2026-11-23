from typing import Any, List

from pydantic import BaseModel

from agentflow.models.ir.schema import AbstractGoal, AbstractQuery, Binding


# Planner: QueryAnalysis
class QueryAnalysisSchema(BaseModel):
    concise_summary: str
    required_skills: str
    relevant_tools: str
    normalized_tools: List[str]
    additional_considerations: str
    abstract_query: AbstractQuery
    initial_bindings: List[Binding]


class QueryAnalysis(BaseModel):
    """The LLM is constrained by `QueryAnalysisSchema`, but the abstraction fields are parsed
    leniently so that an invalid abstraction cannot invalidate the ordinary analysis; they are
    validated separately by `agentflow.models.ir`."""

    concise_summary: str
    required_skills: str
    relevant_tools: str
    normalized_tools: Any = None
    additional_considerations: str
    abstract_query: Any = None
    initial_bindings: Any = None

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        return QueryAnalysisSchema.model_json_schema(*args, **kwargs)

    def __str__(self):
        return f"""
Concise Summary: {self.concise_summary}

Required Skills:
{self.required_skills}

Relevant Tools:
{self.relevant_tools}

Additional Considerations:
{self.additional_considerations}
"""

# Planner: NextStep
class NextStepPlain(BaseModel):
    """The next step without an abstract goal: used when there is no active abstraction tree."""

    justification: str
    context: str
    sub_goal: str
    tool_name: str


class NextStepSchema(NextStepPlain):
    abstract_goal: AbstractGoal


class NextStep(NextStepPlain):
    """Constrained by `NextStepSchema`; abstraction fields are parsed leniently (see QueryAnalysis)."""

    abstract_goal: Any = None

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        return NextStepSchema.model_json_schema(*args, **kwargs)

# Verifier: MemoryVerification
class MemoryVerification(BaseModel):
    analysis: str
    stop_signal: bool


class MemoryVerificationWithOutputsSchema(BaseModel):
    """`output_values` comes before `stop_signal` so that the values are written before the stop
    decision (guided decoding follows the field order). Not a subclass of MemoryVerification,
    whose fields would come first."""

    analysis: str
    output_values: List[Binding]
    stop_signal: bool


class MemoryVerificationWithOutputs(MemoryVerification):
    """Also returns the values of the current step's abstract outputs. Constrained by
    `MemoryVerificationWithOutputsSchema`; `output_values` is parsed leniently so that a malformed
    entry cannot invalidate the stop decision."""

    output_values: Any = None

    @classmethod
    def model_json_schema(cls, *args, **kwargs):
        return MemoryVerificationWithOutputsSchema.model_json_schema(*args, **kwargs)

# Executor: ToolCommand
class ToolCommand(BaseModel):
    analysis: str
    explanation: str
    command: str
