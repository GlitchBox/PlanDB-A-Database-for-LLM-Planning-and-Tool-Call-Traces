"""Input tokens of the 14 runs, per run and per configuration (mean of its runs), for AIME24, AMC23,
Game of 24 and all 370 questions.

The tokens come from the CSVs of lib/count_tokens.py, which counts every agent call offline with the
Qwen3.8-27B tokenizer: the chat template applied to the engine's system prompt and the saved prompt of the
query analysis, every next-step call of the planner, the executor, the verifier and the final answer
(LLM calls made inside tools are not counted). Prompts are saved as they were sent, so the counts are
exact. Each cell is the total over the benchmark's questions.

Run (standard library only):
    python analysis/input_tokens.py --tokens-csv <IR runs' tokens.csv> <baseline's tokens.csv>
The CSVs are written by analysis/run_analysis.sh (or lib/count_tokens.py directly); paper_data/tokens/ holds
the CSVs counted on the cluster for the paper's runs.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from report import BENCHMARKS, RUNS, number, print_tables, read_token_csvs  # noqa: E402


def input_tokens(token_csvs):
    """{results folder: {benchmark or ALL: input tokens of all calls}}."""
    tokens = read_token_csvs(token_csvs)
    values = {}
    for _, _, folder in RUNS:
        try:
            values[folder] = {b: tokens[(folder, b, "all calls", "input", "total tokens")] for b in BENCHMARKS}
        except KeyError as e:
            raise SystemExit(f"{folder}: no input tokens in the CSVs for {e}; count the run's tokens first.")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tokens-csv", nargs="+", required=True, help="lib/count_tokens.py CSVs of the 14 runs")
    args = parser.parse_args()
    print_tables("Input tokens of all agent calls", input_tokens(args.tokens_csv), lambda x, b: number(x),
                 note="Totals over the questions.")


if __name__ == "__main__":
    main()
