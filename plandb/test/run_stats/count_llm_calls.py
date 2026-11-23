"""Count the LLM calls each agent made in every run of a label, and write them side by side to a CSV.

Calls counted per question, from its output JSON:
- planner, query analysis: one, if the analysis ran;
- planner, next step: one per step whose prompt was saved (a step forced from a stored tree makes no call);
- planner, final answer: one per final output (direct_output, and final_output if present);
- verifier: one per step;
- executor: one per step that generated a tool command.
LLM calls made inside tools (e.g. the Python code generator) are not saved and not counted.

The CSV has one row per benchmark (and "all"), call and statistic (total, mean per question), and
one column per run of the label (<label>, <label>_own-run1, ...).

Run from test/:
    python run_stats/count_llm_calls.py <label> [--out <file.csv>]
"""

import argparse
from collections import defaultdict

from runs import ALL, TEST_DIR, find_runs, outputs, write_csv

CALLS = ["planner: query analysis", "planner: next step", "planner: final answer", "planner: all",
         "verifier", "executor", "all LLM calls"]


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


def main():
    parser = argparse.ArgumentParser(description="Compare LLM calls per agent across the runs of a label.")
    parser.add_argument("label", help="e.g. ir_reuse_local_qwen38_t0_fp0_mt8192")
    parser.add_argument("--test-dir", default=TEST_DIR, help="folder holding <benchmark>/results (default: this test/ folder)")
    parser.add_argument("--benchmarks", nargs="*", help="only these benchmarks (default: every benchmark with a run)")
    parser.add_argument("--out", default=None, help="CSV file (default: <label>_llm_calls.csv)")
    args = parser.parse_args()

    runs, benchmarks = find_runs(args.label, args.test_dir, args.benchmarks)
    if not runs:
        raise SystemExit(f"No results folder named {args.label} or {args.label}_* under {args.test_dir}/*/results")
    totals = defaultdict(lambda: defaultdict(float))   # (benchmark, key) -> run -> total
    questions = defaultdict(lambda: defaultdict(int))  # benchmark -> run -> questions
    for run in runs:
        for task in benchmarks:
            for _, d in outputs(args.test_dir, task, run):
                for b in (task, ALL):
                    questions[b][run] += 1
                    for key, value in question_calls(d).items():
                        totals[(b, key)][run] += value

    rows = []
    for b in [ALL] + benchmarks:
        rows.append(((b, "questions", "count"), dict(questions[b])))
        for key in CALLS + ["steps", "steps forced from a stored tree"]:
            rows.append(((b, key, "total"), {r: int(totals[(b, key)][r]) for r in runs if questions[b].get(r)}))
            rows.append(((b, key, "mean per question"),
                         {r: totals[(b, key)][r] / questions[b][r] for r in runs if questions[b].get(r)}))
    out = args.out or f"{args.label}_llm_calls.csv"
    write_csv(out, ["benchmark", "calls", "statistic"], rows, runs)
    print(f"{len(runs)} run(s): {', '.join(runs)}\nbenchmarks: {', '.join(benchmarks)}\nwrote {out}")


if __name__ == "__main__":
    main()
