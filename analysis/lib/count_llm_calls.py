"""Count the LLM calls each agent made for one question, from its output JSON (question_calls):
- planner, query analysis: one, if the analysis ran;
- planner, next step: one per step whose prompt was saved (a step forced from a stored tree makes no call);
- planner, final answer: one per final output (direct_output, and final_output if present);
- verifier: one per step;
- executor: one per step that generated a tool command;
and the question's steps and the steps forced from a stored tree. LLM calls made inside tools (e.g. the
Python code generator) are not saved and not counted. Used by analysis/llm_calls.py and
analysis/reused_steps.py.
"""


def question_calls(d):
    steps = d.get("step_count") or 0
    c = {
        "planner: query analysis": 1 if "query_analysis" in d else 0,
        "planner: next step": sum(1 for s in range(1, steps + 1) if d.get(f"action_predictor_{s}_prompt")),
        "planner: final answer": int("direct_output" in d) + int("final_output" in d),
        "verifier": sum(1 for s in range(1, steps + 1) if d.get(f"verifier_{s}_prompt")),
        "executor": sum(1 for s in range(1, steps + 1) if d.get(f"tool_commander_{s}_prompt")),
    }
    c["planner: all"] = c["planner: query analysis"] + c["planner: next step"] + c["planner: final answer"]
    c["all LLM calls"] = c["planner: all"] + c["verifier"] + c["executor"]
    c["steps"] = steps
    c["steps forced from a stored tree"] = sum(1 for s in range(1, steps + 1)
                                               if f"action_predictor_{s}_prompt" in d and not d[f"action_predictor_{s}_prompt"])
    return c
