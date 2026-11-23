"""Write the output tokens that the one-line count misses (indented and top-level-unindented JSON layouts,
weighted by the layout shares) per run and benchmark, for cost_bars.py.

Uses plandb/test/run_stats/output_layout_tokens.py unchanged: measure() counts every IR run in the three
layouts, and best_estimate() weights the two layouts' extras per call with the layout shares pooled over
all runs, exactly as its per-configuration tables do. The baseline B is not measured: its replies are
saved as written and counted exactly, so it has no extra tokens.

Run with the analysis environment (transformers, or the tokenizers library with --tokenizer-file):
    python analysis/layout_extra_tokens.py <repository folder> --out <out.json>
        [--tokenizer Qwen/Qwen3.8-27B | --tokenizer-file <tokenizer.json>]
Output: {run folder: {benchmark: extra output tokens}}, benchmarks aime24, amc23, gameof24 and all.
"""

import argparse
import json
import os
import sys

RUN_STATS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plandb", "test", "run_stats")
sys.path.insert(0, RUN_STATS)
import output_layout_tokens as L  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="the repository folder (holding baseline/ and plandb/)")
    parser.add_argument("--out", required=True, help="JSON file to write")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.8-27B", help="tokenizer name for transformers (found through HF_HOME)")
    parser.add_argument("--tokenizer-file", help="tokenizer.json for the tokenizers library (instead of --tokenizer)")
    args = parser.parse_args()

    _, _, _, shares, per_run = L.measure(args.root, L.OutputTokens(args.tokenizer, args.tokenizer_file))
    extra = {folder: {bench: sum(L.best_estimate(totals[call], shares[call]) for call in L.STRUCTURED)
                      for bench, totals in run_totals.items()}
             for _, folder, _, run_totals in per_run}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(extra, f, indent=1)
    print("wrote", args.out, f"({len(extra)} runs)")


if __name__ == "__main__":
    main()
