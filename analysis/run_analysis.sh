#!/bin/bash
# Builds the tables and the figure of the paper's results from the 14 runs (the local runs by default, or
# the paper's runs with --paper-runs, which write to analysis/output_paper/ instead of analysis/output/):
#
#   analysis/output/accuracy.md           accuracy per configuration and benchmark (paper: accuracy table)
#   analysis/output/verdicts/<run>.json   per-question verdict of every run, with the scorer's reasoning
#   analysis/output/tokens/*.csv          input and output tokens of every agent call, per run and benchmark
#   analysis/output/layout_extra_tokens.json  estimated output tokens lost to JSON whitespace (IR runs)
#   analysis/output/tokens.md             token tables per configuration (counted and adjusted output)
#   analysis/output/llm_calls.md          LLM calls of the steps, calls per step, steps per question
#   analysis/output/inference_time.md     inference time, total and per question
#   analysis/output/cost.md               the values of the cost figure, with the change vs. Baseline
#   analysis/output/cost_totals.pdf/.png  the cost figure: input tokens, output tokens, LLM calls and
#                                         inference time per benchmark (paper: cost figure)
#
# Usage: bash analysis/run_analysis.sh [--paper-runs] [--paper-tokens]
#   --paper-runs    analyze the paper's 14 runs (paper_data/runs/, unpacked into paper_runs/ by
#                   analysis/unpack_paper_runs.sh, which this script calls if paper_runs/ is missing)
#                   instead of the local runs; the outputs go to analysis/output_paper/.
#   --paper-tokens  with --paper-runs: take the tokens from the CSVs counted on the cluster
#                   (paper_data/tokens/) instead of counting them again (the counts are identical).
#
# Needs: every one of the 14 runs complete (experiments/run_all.sh) unless --paper-runs, and the analysis environment
# (setup/setup_analysis_env.sh) for the token counts and the figure. The other scripts use the Python
# standard library only. No GPU or model server is needed.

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

# ROOT holds baseline/ and plandb/ with the runs' results, question logs and job logs.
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

mkdir -p "$OUT/tokens"
RUN_STATS_DIR="$PLANDB_DIR/test"
cd "$RUN_STATS_DIR"

echo "1/6 Accuracy (offline scorer) -> $OUT/accuracy.md"
python run_stats/verdicts.py "$ROOT" --out "$OUT/verdicts" | tee "$OUT/accuracy.md"

if [ "$PAPER_TOKENS" = yes ]; then
    TOKEN_CSVS=("$REPO_ROOT/paper_data/tokens/ir_reuse_qwen38_tokens_bt_all_runs.csv"
                "$REPO_ROOT/paper_data/tokens/baseline_qwen38_tokens_after_scored_reuse.csv")
    echo "2/6 Tokens: the paper's CSVs (paper_data/tokens/)"
else
    TOKEN_CSVS=("$OUT/tokens/${C0_RESULTS_LABEL}_tokens.csv" "$OUT/tokens/${BASELINE_RESULTS_LABEL}_tokens.csv")
    echo "2/6 Tokens of every agent call, with the Qwen3.8-27B tokenizer -> $OUT/tokens/"
    python run_stats/count_tokens.py "$C0_RESULTS_LABEL" --test-dir "$ROOT/plandb/test" --out "${TOKEN_CSVS[0]}"
    python run_stats/count_tokens.py "$BASELINE_RESULTS_LABEL" --test-dir "$ROOT/baseline/test" --out "${TOKEN_CSVS[1]}"
fi

echo "3/6 Output tokens lost to JSON whitespace (IR runs) -> $OUT/layout_extra_tokens.json"
python "$REPO_ROOT/analysis/layout_extra_tokens.py" "$ROOT" --out "$OUT/layout_extra_tokens.json"
python run_stats/output_layout_tokens.py "$ROOT" --tokens-csv "${TOKEN_CSVS[@]}" > "$OUT/tokens.md"

echo "4/6 LLM calls -> $OUT/llm_calls.md"
python run_stats/calls_tables.py "$ROOT" --token-csvs "${TOKEN_CSVS[@]}" | tee "$OUT/llm_calls.md"

echo "5/6 Inference time -> $OUT/inference_time.md"
python run_stats/inference_time.py "$ROOT" | tee "$OUT/inference_time.md"

echo "6/6 Cost figure and tables -> $OUT/cost_totals.pdf, $OUT/cost.md"
python "$REPO_ROOT/analysis/cost_bars.py" "$ROOT" --layout-extra "$OUT/layout_extra_tokens.json" \
    --token-csvs "${TOKEN_CSVS[@]}" --out "$OUT/cost_totals.pdf" "$OUT/cost_totals.png" | tee "$OUT/cost.md"

echo
echo "Done. Tables (markdown) and figures are in $OUT"
