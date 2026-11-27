"""Output tokens of the 14 runs, per run and per configuration (mean of its runs), for AIME24, AMC23,
Game of 24 and all 370 questions.

Output tokens = counted + estimated JSON whitespace, as in the paper:
  - counted: the CSVs of lib/count_tokens.py, which count the reply of every agent call (query analysis,
    every next-step call of the planner, the executor, the verifier and the final answer) offline with the
    Qwen3.8-27B tokenizer; LLM calls made inside tools are not counted;
  - estimated JSON whitespace (IR runs only): the IR runs save a structured reply after parsing, which drops
    the whitespace of the JSON the model wrote, so the count rebuilds it on one line.
    lib/output_layout_tokens.py counts each such reply again with the JSON indented and with the top-level
    keys unindented, the two layouts the model used, and weights the two by how often each layout appears
    among the replies that were saved as written (pooled over the IR runs). The baseline saves every reply
    as written, so it needs no estimate.
The counted output of every IR run is checked against the CSVs. Each cell is the total over the
benchmark's questions; a third table gives the estimate alone.

Run with the analysis environment (needs the tokenizer: transformers, or the tokenizers library with
--tokenizer-file):
    python analysis/output_tokens.py <root> --tokens-csv <IR runs' tokens.csv> <baseline's tokens.csv>
where <root> holds baseline/ and plandb/ with the runs' results (the repository, or paper_runs/).
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from report import BENCHMARKS, RUNS, print_tables, read_token_csvs  # noqa: E402
import output_layout_tokens as L  # noqa: E402


def whitespace_estimate(root, tokenizer, tokenizer_file):
    """{results folder: {benchmark or ALL: (one-line output tokens, estimated whitespace tokens)}} of the IR runs."""
    _, _, _, shares, per_run = L.measure(root, L.OutputTokens(tokenizer, tokenizer_file))
    return {folder: {bench: (sum(totals[call][L.ONE_LINE] for call in [*L.STRUCTURED, "planner: final answer"]),
                             sum(L.best_estimate(totals[call], shares[call]) for call in L.STRUCTURED))
                     for bench, totals in run_totals.items()}
            for _, folder, _, run_totals in per_run}


def output_tokens(root, token_csvs, tokenizer, tokenizer_file):
    """({results folder: {benchmark: output tokens}}, {results folder: {benchmark: estimated whitespace}})."""
    tokens = read_token_csvs(token_csvs)
    estimate = whitespace_estimate(root, tokenizer, tokenizer_file)
    values, extra = {}, {}
    for config, _, folder in RUNS:
        values[folder], extra[folder] = {}, {}
        for b in BENCHMARKS:
            key = (folder, b, "all calls", "output", "total tokens")
            if key not in tokens:
                raise SystemExit(f"{folder}: no output tokens in the CSVs for {b}; count the run's tokens first.")
            counted = tokens[key]
            added = 0.0
            if folder in estimate:
                one_line, added = estimate[folder][b]
                if abs(one_line - counted) > 0.5:
                    raise SystemExit(f"{folder}/{b}: counted output {one_line:,} differs from the CSV's {counted:,.0f}")
            values[folder][b] = counted + added
            extra[folder][b] = added
    return values, extra


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="the folder holding baseline/ and plandb/ with the runs' results")
    parser.add_argument("--tokens-csv", nargs="+", required=True, help="lib/count_tokens.py CSVs of the 14 runs")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.8-27B", help="tokenizer name for transformers (found through HF_HOME)")
    parser.add_argument("--tokenizer-file", help="tokenizer.json for the tokenizers library (instead of --tokenizer)")
    args = parser.parse_args()

    values, extra = output_tokens(args.root, args.tokens_csv, args.tokenizer, args.tokenizer_file)
    print_tables("Output tokens of all agent calls (counted + estimated JSON whitespace)", values,
                 lambda x, b: f"{x:,.0f}",
                 note="Totals over the questions.")
    print_tables("Estimated JSON whitespace included above", extra, lambda x, b: f"{x:,.0f}",
                 note="0 for the baseline, whose replies are saved as written.")


if __name__ == "__main__":
    main()
