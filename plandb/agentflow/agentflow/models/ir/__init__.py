"""Schema-based IR for AgentFlow abstraction: abstract_query, abstract_goal, and runtime bindings."""

from agentflow.models.ir.canonical import ir_fingerprint, serialize_ir
from agentflow.models.ir.runtime import (
    AbstractionTree,
    GoalAbstraction,
    QueryAbstraction,
    RuntimeBindings,
    build_goal_abstraction,
    build_query_abstraction,
)
from agentflow.models.ir.schema import AbstractGoal, AbstractOperation, AbstractQuery, Binding
from agentflow.models.ir.validation import IRError, IRErrorCode
from agentflow.models.ir.vocabulary import Operation, VariableType

__all__ = [
    "AbstractGoal",
    "AbstractionTree",
    "AbstractOperation",
    "AbstractQuery",
    "Binding",
    "GoalAbstraction",
    "IRError",
    "IRErrorCode",
    "Operation",
    "QueryAbstraction",
    "RuntimeBindings",
    "VariableType",
    "build_goal_abstraction",
    "build_query_abstraction",
    "ir_fingerprint",
    "serialize_ir",
]
