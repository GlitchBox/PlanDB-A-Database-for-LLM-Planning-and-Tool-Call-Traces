#!/bin/bash
# Runs one experiment run: AIME24, AMC23 and Game of 24 (370 questions) with one code tree and one set of
# options, against the two model servers (start them first: bash serve/start_servers.sh). This is the
# local counterpart of the Slurm job script the paper's runs used (one run = one job).
#
# Usage:
#   bash experiments/run_benchmarks.sh <plandb|baseline> <label> <results folder> [options for run.sh]
#
#   plandb|baseline   code tree: AgentFlow with the IR and plan reuse, or the original AgentFlow
#   label             label given to run.sh; run.sh appends the setting (_t0_fp0_mt8192) and, for a
#                     reuse run, the experiment (_all-run1, _all-scheme1-bt-run2, ...)
#   results folder    the folder name that run.sh will write to (<tree>/test/<benchmark>/results/<folder>);
#                     it names the job log and is checked at the end
#   options           --planner-temperature 0 --planner-frequency-penalty 0 --max-tokens 8192 and, for a reuse
#                     run, --tree-store <file> --reuse-experiment all --reuse-run <n>
#                     [--reuse-choice uniform|scheme1|scheme2] [--reuse-backtrack yes|no]
#                     (see <tree>/test/benchmark_options.sh)
#
# Output of every question: <tree>/test/<benchmark>/results/<folder>/output_<i>.json and
# <tree>/test/<benchmark>/logs/<folder>/<i>.log. The whole run's output is appended to the job log
# <tree>/agentflow_benchmarks_<folder>.log, which analysis/run_analysis.sh reads for the inference time.
# Running the same command again resumes: run.sh skips the questions that already have an output file.
# run.sh solves 4 questions at a time (GNU parallel), each limited to 10 steps and 720 seconds.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

USAGE="Usage: bash experiments/run_benchmarks.sh <plandb|baseline> <label> <results folder> [options for run.sh]"
[ $# -ge 3 ] || die "$USAGE"
case "$1" in
    plandb) TREE_DIR="$PLANDB_DIR" ;;
    baseline) TREE_DIR="$BASELINE_DIR" ;;
    *) die "$USAGE" ;;
esac
LABEL="$2"
RESULTS_FOLDER="$3"
shift 3
OPTIONS=("$@")

activate_agentflow "$TREE_DIR"
command -v parallel > /dev/null || die "GNU parallel is not installed (run.sh solves four questions at a time with it)."
command -v curl > /dev/null || die "curl is not installed."

for port_model in "$PLANNER_PORT:$PLANNER_MODEL_NAME" "$AGENTS_PORT:$AGENTS_MODEL_NAME"; do
    port="${port_model%%:*}"; model="${port_model#*:}"
    curl -s --fail "http://localhost:${port}/v1/models" | grep -q "\"id\":\"$model\"" \
        || die "No server serves $model on port $port. Start the servers first: bash serve/start_servers.sh"
done

# AgentFlow's vLLM engine reads VLLM_BASE_URL / VLLM_API_KEY (every agent but the main planner); run.sh
# passes the planner server to solve.py as --base_url. The local servers accept any key.
export VLLM_BASE_URL="http://localhost:${AGENTS_PORT}/v1"
export VLLM_API_KEY="dummy-token"

JOB_LOG="$TREE_DIR/agentflow_benchmarks_${RESULTS_FOLDER}.log"
exec > >(tee -a "$JOB_LOG") 2>&1

echo "========================================================="
echo "Run           : $RESULTS_FOLDER"
echo "Code tree     : $TREE_DIR"
echo "Label         : $LABEL"
echo "Options       : ${OPTIONS[*]}"
echo "Host          : $(hostname)"
echo "Planner GPUs  : $PLANNER_GPUS; agents GPUs: $AGENTS_GPUS"
echo "Start         : $(date '+%Y-%m-%d %H:%M:%S')"
echo "Job log       : $JOB_LOG"
echo "========================================================="

declare -A EXPECTED=([aime24]=30 [amc23]=40 [gameof24]=300)
for task in "${TASKS[@]}"; do
    echo
    echo "---------------- $task ----------------"
    start=$(date +%s)
    (cd "$TREE_DIR/test/$task" && bash run.sh "$LABEL" "${OPTIONS[@]}") \
        || die "run.sh failed for $task (exit code $?)."
    elapsed=$(( $(date +%s) - start ))
    echo "$task finished in $((elapsed / 3600))h $(((elapsed % 3600) / 60))m $((elapsed % 60))s"
done

echo
missing=0
for task in "${TASKS[@]}"; do
    folder="$TREE_DIR/test/$task/results/$RESULTS_FOLDER"
    [ -d "$folder" ] || die "run.sh did not write $folder: the results folder name does not match the options."
    found=$(find "$folder" -maxdepth 1 -name 'output_*.json' | wc -l | tr -d ' ')
    echo "$task: $found of ${EXPECTED[$task]} outputs"
    (( found >= EXPECTED[$task] )) || missing=1
done
echo "End           : $(date '+%Y-%m-%d %H:%M:%S')"
[ "$missing" = 0 ] || die "Some questions have no output (see the question logs). Run the same command again to retry them."
echo "Run $RESULTS_FOLDER is complete."
