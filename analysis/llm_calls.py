"""LLM calls of the steps of the 14 runs, per run and per configuration (mean of its runs), for AIME24,
AMC23, Game of 24 and all 370 questions, counted from the output JSONs.

Per question (lib/count_llm_calls.question_calls), the step calls are the planner's next-step calls (one
per step whose prompt was saved; a step forced from a stored tree has an empty prompt and makes no call),
the verifier's calls and the executor's calls. The query analysis and the final answer add one call each
to every question in every configuration and are left out; LLM calls made inside tools are not saved and
not counted. Each cell is the total over the benchmark's questions.

With --tokens-csv (the CSVs of lib/count_tokens.py), the totals are also checked against the CSVs' call
counts, and the script stops on any difference.

Run (standard library only):
    python analysis/llm_calls.py <root> [--tokens-csv <tokens.csv> ...]
where <root> holds baseline/ and plandb/ with the runs' results (the repository, or paper_runs/).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from count_llm_calls import question_calls  # noqa: E402
from report import ALL, RUNS, TASKS, number, print_tables, read_token_csvs, run_outputs  # noqa: E402

STEP_CALLS = ("planner: next step", "verifier", "executor")


def count_calls(root):
    """{results folder: {benchmark or ALL: step calls}}, summed over the questions."""
    values = {}
    for _, test_dir, folder in RUNS:
        values[folder] = {b: 0 for b in [*TASKS, ALL]}
        for task in TASKS:
            for _, d in run_outputs(root, test_dir, folder, task):
                calls = sum(question_calls(d)[k] for k in STEP_CALLS)
                values[folder][task] += calls
                values[folder][ALL] += calls
    return values


def cross_check(values, token_csvs):
    tokens = read_token_csvs(token_csvs)
    bad = [(f, b) for f in values for b in values[f]
           if values[f][b] != sum(tokens[(f, b, k, "", "calls")] for k in STEP_CALLS)]
    if bad:
        raise SystemExit(f"call totals differ from the token CSVs: {bad}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="the folder holding baseline/ and plandb/ with the runs' results")
    parser.add_argument("--tokens-csv", nargs="+", help="lib/count_tokens.py CSVs of the runs, to check the call totals against")
    args = parser.parse_args()

    values = count_calls(args.root)
    if args.tokens_csv:
        cross_check(values, args.tokens_csv)
    print_tables("LLM calls of the steps (planner next step + verifier + executor)", values, lambda c, b: number(c),
                 note="Totals over the questions." + (" Checked against the token CSVs." if args.tokens_csv else ""))


if __name__ == "__main__":
    main()
