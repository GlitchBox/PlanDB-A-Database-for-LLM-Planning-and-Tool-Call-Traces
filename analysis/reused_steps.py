"""Reused steps vs total steps of the 14 runs, per run and per configuration (mean of its runs), for AIME24,
AMC23, Game of 24 and all 370 questions, counted from the output JSONs.

Per question, from lib/count_llm_calls.question_calls:
  - total steps = step_count;
  - reused steps = steps forced from a stored tree: steps whose planner prompt was saved empty (the step was
    taken from the stored tree, so the planner made no next-step call).
Where an output has a tree_reuse record, the reused count is checked against its forced_steps and against
the steps it marks "forced"; the script stops on any difference. Baseline and C0 do not reuse (no
tree_reuse record, no forced step), so their reused count is 0.

Each cell is "reused / total (reused %)": steps summed over the benchmark's questions (averaged over the
runs in the configuration table); the percentage is reused / total of those numbers.

Run (standard library only):
    python analysis/reused_steps.py <root>
where <root> holds baseline/ and plandb/ with the runs' results (the repository, or paper_runs/).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from count_llm_calls import question_calls  # noqa: E402
from report import ALL, RUNS, TASKS, number, percent, print_tables, run_outputs  # noqa: E402

REUSED = "steps forced from a stored tree"


def reused_steps(d, where):
    """(reused steps, total steps) of one question, after checking the reused count against tree_reuse."""
    c = question_calls(d)
    tr = d.get("tree_reuse")
    if tr:
        marked = sum(1 for s in tr.get("steps") or [] if s.get("how") == "forced")
        if not c[REUSED] == tr.get("forced_steps") == marked:
            raise SystemExit(f"{where}: {c[REUSED]} steps with an empty planner prompt, "
                             f"tree_reuse.forced_steps {tr.get('forced_steps')}, {marked} steps marked forced")
    return c[REUSED], c["steps"]


def count(root):
    """{results folder: {benchmark or ALL: (reused steps, total steps)}}, summed over the questions."""
    values = {}
    for _, test_dir, folder in RUNS:
        sums = {b: [0, 0] for b in [*TASKS, ALL]}
        for task in TASKS:
            for i, d in run_outputs(root, test_dir, folder, task):
                reused, steps = reused_steps(d, f"{folder}/{task}/output_{i}")
                for b in (task, ALL):
                    sums[b][0] += reused
                    sums[b][1] += steps
        values[folder] = {b: tuple(v) for b, v in sums.items()}
    return values


def cell(value, benchmark):
    reused, total = value
    return f"{number(reused)} / {number(total)} ({percent(reused, total)}%)" if total else "0 / 0"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="the folder holding baseline/ and plandb/ with the runs' results")
    args = parser.parse_args()
    print_tables("Reused steps / total steps (reused %)", count(args.root), cell,
                 note="Reused steps are steps forced from a stored tree; totals over the questions.")


if __name__ == "__main__":
    main()
