"""LLM calls, LLM calls per turn and turns of the reuse and backtracking experiments, counted from
the output JSONs.

Runs: verdicts.RUNS (the same 14 runs as the accuracy table). Per question, count_llm_calls.question_calls
counts the step calls: planner next step (saved action_predictor_<s>_prompt; a step forced from a stored
tree has an empty prompt and made no call) + verifier + executor. Query analysis and the final answer
are left out. Turns = step_count.

Tables (one column per benchmark and one for all 370 questions; 2-run configurations are averaged):
  - Total LLM calls: summed over the questions, mean over the runs.
  - LLM calls per turn, per question: calls / steps of each question, averaged over the questions of
    all runs (the definition of the earlier slides).
  - LLM calls per turn, pooled: total calls / total turns.
  - Turns: steps summed over the questions, mean over the runs.
  - Turns per question: steps of each question, averaged over the questions of all runs
    (= total steps of all runs / (questions x runs) = Turns / questions).

Every run must have 30/40/300 outputs, and its call totals are checked against the "calls" rows of
the token CSVs that count_tokens.py wrote for the runs (TOKEN_CSVS, or --token-csvs); the script stops on
any difference.

Run from plandb/test/ (standard library only):
    python run_stats/calls_tables.py <repository folder> [--token-csvs <tokens.csv> ...]
"""

import argparse
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from count_llm_calls import question_calls  # noqa: E402
from runs import outputs  # noqa: E402
from verdicts import RUNS, TASKS  # noqa: E402

STEP_CALLS = ("planner: next step", "verifier", "executor")
ALL = "all"
TOKEN_CSVS = [  # under the repository folder (written by analysis/run_analysis.sh with count_tokens.py);
    # rows (run, benchmark, key, sub, "calls", ...)
    "analysis/output/tokens/baseline_local_qwen38_t0_fp0_mt8192_tokens.csv",
    "analysis/output/tokens/ir_reuse_local_qwen38_t0_fp0_mt8192_tokens.csv",
]


def count_runs(root):
    """folder -> benchmark (and "all") -> list of (step calls, steps), one pair per question."""
    per = {}
    for _, test_dir, folder in RUNS:
        per[folder] = {b: [] for b in [*TASKS, ALL]}
        for task, n in TASKS.items():
            got = list(outputs(os.path.join(root, test_dir), task, folder))
            if len(got) != n:
                raise SystemExit(f"{folder}/{task}: {len(got)} outputs, expected {n}")
            for _, d in got:
                c = question_calls(d)
                pair = (sum(c[k] for k in STEP_CALLS), c["steps"])
                per[folder][task].append(pair)
                per[folder][ALL].append(pair)
    return per


def read_token_csv(path):
    rows = list(csv.reader(open(path)))
    header, values = rows[0], {}
    for r in rows[1:]:
        for run, x in zip(header[4:], r[4:]):
            try:
                values[(run, *r[:4])] = float(x)
            except ValueError:
                pass
    return values


def cross_check(root, per, token_csvs=None):
    tok = {}
    for rel in token_csvs or TOKEN_CSVS:
        tok.update(read_token_csv(os.path.join(root, rel)))
    bad = [(f, b) for f in per for b in per[f]
           if sum(c for c, _ in per[f][b]) != sum(tok[(f, b, k, "", "calls")] for k in STEP_CALLS)]
    if bad:
        raise SystemExit(f"call totals differ from the token CSVs: {bad}")
    zero = {f: sum(1 for _, s in per[f][ALL] if not s) for f in per}
    print(f"{len(per)} runs; call totals equal the token CSVs; questions with 0 steps: "
          f"{ {f: z for f, z in zero.items() if z} or 'none'}")


def num(x):
    return f"{int(x):,}" if x == int(x) else f"{x:,.1f}"


def total(per, folders, b, i):
    """Sum of item i (0 = calls, 1 = steps) over the questions, mean over the runs."""
    return sum(sum(p[i] for p in per[f][b]) for f in folders) / len(folders)


def per_question_ratio(per, folders, b):
    ratios = [c / s for f in folders for c, s in per[f][b] if s]
    return f"{sum(ratios) / len(ratios):.3f}"


def per_question_steps(per, folders, b):
    steps = [s for f in folders for _, s in per[f][b]]  # every question counts, 0-step ones too
    return f"{sum(steps) / len(steps):.3f}"


def pooled_ratio(per, folders, b):
    return f"{total(per, folders, b, 0) / total(per, folders, b, 1):.3f}"


TABLES = [
    ("Total LLM calls (planner next step + verifier + executor), mean over runs",
     lambda per, fs, b: num(total(per, fs, b, 0))),
    ("LLM calls per turn, per question (calls / steps of each question; mean over questions and runs)",
     per_question_ratio),
    ("LLM calls per turn, pooled (total calls / total turns)", pooled_ratio),
    ("Turns (total steps), mean over runs", lambda per, fs, b: num(total(per, fs, b, 1))),
    ("Turns per question (steps of each question; mean over questions and runs)", per_question_steps),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="the repository folder (holding baseline/ and plandb/)")
    parser.add_argument("--token-csvs", nargs="+", default=None,
                        help="count_tokens.py CSVs of the runs (absolute, or relative to root; default: TOKEN_CSVS)")
    args = parser.parse_args()

    per = count_runs(args.root)
    cross_check(args.root, per, args.token_csvs)
    configs = {}
    for config, _, folder in RUNS:
        configs.setdefault(config, []).append(folder)
    n_all = sum(TASKS.values())
    for title, value in TABLES:
        print(f"\n### {title}\n")
        print("| Experiments | Runs | AIME24 (30) | AMC23 (40) | GameOf24 (300) | "
              f"{n_all} Questions |\n|---|---|---|---|---|---|")
        for config, folders in configs.items():
            cells = [value(per, folders, b) for b in [*TASKS, ALL]]
            print(f"| {config} | {len(folders)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
