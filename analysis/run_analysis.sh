#!/bin/bash
# Reports the paper's measures for the 14 runs, one script and one markdown file per measure. Each file
# has a per-run table (14 rows) and a per-configuration table (mean of the two runs of each reuse
# configuration), with AIME24, AMC23, Game of 24 and all 370 questions as separate columns:
#
#   accuracy.md       analysis/accuracy.py       correct answers and accuracy (offline scorer)
#   input_tokens.md   analysis/input_tokens.py   input tokens of all agent calls
#   output_tokens.md  analysis/output_tokens.py  output tokens of all agent calls (+ JSON-whitespace estimate)
#   llm_calls.md      analysis/llm_calls.py      LLM calls of the steps
#   reused_steps.md   analysis/reused_steps.py   reused steps vs total steps, numbers and percentages
#
# The files go to analysis/output/ (local runs) or analysis/output_paper/ (--paper-runs), with the token
# CSVs that the two token scripts read (tokens/) and every question's verdict (verdicts/).
#
# Usage: bash analysis/run_analysis.sh [--paper-runs] [--paper-tokens]
#   --paper-runs    report the paper's 14 runs (paper_data/runs/, unpacked into paper_runs/ by
#                   analysis/unpack_paper_runs.sh, which this script calls if paper_runs/ is missing)
#                   instead of the local runs.
#   --paper-tokens  with --paper-runs: take the token counts from the CSVs counted on the cluster
#                   (paper_data/tokens/) instead of counting them again (the counts are identical).
#
# Needs: every one of the 14 runs complete (experiments/run_all.sh) unless --paper-runs, and the analysis
# environment (setup/setup_analysis_env.sh), whose tokenizer the token counts use. No GPU or model server.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

PAPER_RUNS=no
PAPER_TOKENS=no
for arg in "$@"; do
    case "$arg" in
        --paper-runs) PAPER_RUNS=yes ;;
        --paper-tokens) PAPER_TOKENS=yes ;;
        *) die "Usage: bash analysis/run_analysis.sh [--paper-runs] [--paper-tokens]" ;;
    esac
done
[ "$PAPER_TOKENS" = no ] || [ "$PAPER_RUNS" = yes ] || die "--paper-tokens needs --paper-runs (the CSVs count the paper's runs)."

# ROOT holds baseline/ and plandb/ with the runs' results and question logs.
if [ "$PAPER_RUNS" = yes ]; then
    ROOT="$REPO_ROOT/paper_runs"
    OUT="$REPO_ROOT/analysis/output_paper"
    if [ ! -d "$ROOT/plandb" ] || [ ! -d "$ROOT/baseline" ]; then
        bash "$REPO_ROOT/analysis/unpack_paper_runs.sh" "$ROOT"
    fi
else
    ROOT="$REPO_ROOT"
    OUT="$REPO_ROOT/analysis/output"
fi

require_file "$ANALYSIS_VENV/bin/activate" "Build the analysis environment first: bash setup/setup_analysis_env.sh"
# shellcheck source=/dev/null
source "$ANALYSIS_VENV/bin/activate"

A="$REPO_ROOT/analysis"
mkdir -p "$OUT/tokens"

if [ "$PAPER_TOKENS" = yes ]; then
    TOKEN_CSVS=("$REPO_ROOT/paper_data/tokens/ir_reuse_qwen38_tokens_bt_all_runs.csv"
                "$REPO_ROOT/paper_data/tokens/baseline_qwen38_tokens_after_scored_reuse.csv")
    echo "0/5 Token counts: the paper's CSVs (paper_data/tokens/)"
else
    TOKEN_CSVS=("$OUT/tokens/${C0_RESULTS_LABEL}_tokens.csv" "$OUT/tokens/${BASELINE_RESULTS_LABEL}_tokens.csv")
    echo "0/5 Counting the tokens of every agent call with the Qwen3.8-27B tokenizer -> $OUT/tokens/"
    python "$A/lib/count_tokens.py" "$C0_RESULTS_LABEL" --test-dir "$ROOT/plandb/test" --out "${TOKEN_CSVS[0]}"
    python "$A/lib/count_tokens.py" "$BASELINE_RESULTS_LABEL" --test-dir "$ROOT/baseline/test" --out "${TOKEN_CSVS[1]}"
fi

echo "1/5 Accuracy -> $OUT/accuracy.md"
python "$A/accuracy.py" "$ROOT" --verdicts "$OUT/verdicts" > "$OUT/accuracy.md"

echo "2/5 Input tokens -> $OUT/input_tokens.md"
python "$A/input_tokens.py" --tokens-csv "${TOKEN_CSVS[@]}" > "$OUT/input_tokens.md"

echo "3/5 Output tokens -> $OUT/output_tokens.md"
python "$A/output_tokens.py" "$ROOT" --tokens-csv "${TOKEN_CSVS[@]}" > "$OUT/output_tokens.md"

echo "4/5 LLM calls -> $OUT/llm_calls.md"
python "$A/llm_calls.py" "$ROOT" --tokens-csv "${TOKEN_CSVS[@]}" > "$OUT/llm_calls.md"

echo "5/5 Reused steps vs total steps -> $OUT/reused_steps.md"
python "$A/reused_steps.py" "$ROOT" > "$OUT/reused_steps.md"

echo
echo "Done. The tables are in $OUT"
