"""Find the backtracking triggers in finished runs, offline (backtracking experiment, analyses B1 and B3).

For every question of each run, the triggers on its tree walk (agentflow.models.ir.reuse.step_triggers):
a forced step whose tool failed, whose verifier reply had no output values, or whose outputs were
all left unbound; and a node reached with children but none usable. The same rules as the runs
with backtracking apply, so runs without backtracking (the controls) show where a backtrack would
have started. In runs with backtracking, the failures found offline are checked against the ones
the run recorded, and any mismatch is listed.

T is the set of questions with at least one trigger in any of the runs given: run it on an arm's
two control runs to get that arm's comparison set T_arm, before looking at the backtracking runs.

Run from test/:
    uv run --no-sync python tree_reuse/triggers.py --run <results folder name> [--run ...] --out <file.json>
for example --run ir_reuse_local_qwen38_t0_fp0_mt8192_all-run1 --run ir_reuse_local_qwen38_t0_fp0_mt8192_all-run2.
"""

import argparse
import json
import os
import sys
from collections import Counter

from agentflow.models.ir.reuse import NO_USABLE_CHILD, TRIGGERS, question_id, step_triggers

TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TASKS = ["aime24", "amc23", "gameof24"]


def run_outputs(test_dir: str, task: str, run: str):
    sys.path.insert(0, os.path.join(TEST_DIR, "run_stats"))
    from runs import outputs
    return outputs(test_dir, task, run)


def recorded_failures(output):
    """(step, trigger) of the failures a run with backtracking recorded on its forced steps."""
    record = output.get("tree_reuse") or {}
    return sorted((s["step"], s["failure"]["trigger"]) for s in record.get("steps") or [] if s.get("failure"))


def analyse_run(test_dir: str, run: str):
    questions, summary, mismatches = {}, {}, []
    for task in TASKS:
        counts = Counter()
        for index, output in run_outputs(test_dir, task, run):
            record = output.get("tree_reuse") or {}
            counts["questions"] += 1
            if not record.get("found"):
                continue
            counts["on a tree"] += 1
            triggers = step_triggers(output)
            qid = question_id(task, index)
            questions[qid] = {"triggers": triggers, "first": triggers[0]["step"] if triggers else None,
                              "forced_steps": record.get("forced_steps", 0)}
            if triggers:
                counts["with a trigger"] += 1
            for t in triggers:
                counts[t["trigger"]] += 1
            if record.get("backtrack"):
                offline = sorted((t["step"], t["trigger"]) for t in triggers if t["trigger"] != NO_USABLE_CHILD)
                if offline != recorded_failures(output):
                    mismatches.append({"question": qid, "offline": offline, "recorded": recorded_failures(output)})
        if counts["questions"]:
            summary[task] = dict(counts)
    return questions, summary, mismatches


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--run", action="append", required=True,
                        help="Results folder name of a run (in <task>/results/); repeat for several runs.")
    parser.add_argument("--out", required=True, help="JSON file to write.")
    parser.add_argument("--test-dir", default=TEST_DIR, help="Folder with <task>/results (default: this test/).")
    args = parser.parse_args()

    runs, union = {}, set()
    for run in args.run:
        questions, summary, mismatches = analyse_run(args.test_dir, run)
        if not summary:
            sys.exit(f"No outputs for {run} in {args.test_dir}/<task>/results.")
        runs[run] = {"summary": summary, "questions": questions, "mismatches": mismatches}
        union.update(q for q, entry in questions.items() if entry["triggers"])
        print(run)
        for task, counts in summary.items():
            by_type = ", ".join(f"{t}: {counts.get(t, 0)}" for t in TRIGGERS)
            print(f"  {task}: {counts['questions']} questions, {counts.get('on a tree', 0)} on a tree, "
                  f"{counts.get('with a trigger', 0)} with a trigger ({by_type})")
        if mismatches:
            print(f"  {len(mismatches)} questions where the offline failures differ from the recorded ones "
                  f"(first: {mismatches[0]})")

    with open(args.out, "w") as f:
        json.dump({"runs": runs, "definition": "questions with at least one backtracking trigger in any of the runs",
                   "T": sorted(union)}, f, indent=1)
    print(f"Wrote {args.out}: T has {len(union)} questions")


if __name__ == "__main__":
    main()
