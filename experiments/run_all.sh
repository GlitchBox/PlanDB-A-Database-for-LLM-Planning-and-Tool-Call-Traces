#!/bin/bash
# Runs the 14 experiment runs one after another on this machine, in an order that respects their
# dependencies, and builds the plan stores in between:
#
#    #  Run              Code tree  Store              Choice   Backtracking  Results folder (in <tree>/test/<benchmark>/results/)
#    1  Baseline         baseline   -                  -        -             baseline_local_qwen38_t0_fp0_mt8192
#    2  C0               plandb     - (IR, no reuse)   -        -             ir_reuse_local_qwen38_t0_fp0_mt8192
#       -> build the stores from C0 (experiments/build_stores.sh)
#    3  C_all run 1      plandb     store.json         uniform  no            ..._all-run1
#    4  C_all run 2      plandb     store.json         uniform  no            ..._all-run2
#    5  C_all_bt run 1   plandb     store.json         uniform  yes           ..._all-bt-run1
#    6  C_all_bt run 2   plandb     store.json         uniform  yes           ..._all-bt-run2
#    7  C_scheme1 run 1  plandb     store_scored.json  scheme1  no            ..._all-scheme1-run1
#    8  C_scheme1 run 2  plandb     store_scored.json  scheme1  no            ..._all-scheme1-run2
#    9  C_scheme1_bt 1   plandb     store_scored.json  scheme1  yes           ..._all-scheme1-bt-run1
#   10  C_scheme1_bt 2   plandb     store_scored.json  scheme1  yes           ..._all-scheme1-bt-run2
#   11  C_scheme2 run 1  plandb     store_scored.json  scheme2  no            ..._all-scheme2-run1
#   12  C_scheme2 run 2  plandb     store_scored.json  scheme2  no            ..._all-scheme2-run2
#   13  C_scheme2_bt 1   plandb     store_scored.json  scheme2  yes           ..._all-scheme2-bt-run1
#   14  C_scheme2_bt 2   plandb     store_scored.json  scheme2  yes           ..._all-scheme2-bt-run2
#
# Dependencies: every reuse run (3-14) reads a store built from C0 (2); the scored runs (7-14) read the
# scored store. The baseline (1) depends on nothing. The reuse runs do not depend on one another (each
# backtracking run is compared with the run of the same rule and run number without backtracking, but
# does not read it). Every run uses reuse experiment "all" (a question may follow any stored path, its
# own included), main planner temperature 0, frequency penalty 0 and 8,192 output tokens. The run number
# seeds the random choices (uniform rule, tie-breaking), so the two runs of a configuration can differ.
#
# Usage: bash experiments/run_all.sh [--paper-store] [--from <n>] [--to <n>] [--keep-servers]
#   --paper-store   build no store from the local C0: copy the stores built from the paper's C0
#                   (paper_data/stores/), so the reuse runs walk exactly the paper's trees. C0 still runs
#                   unless excluded with --from 3.
#   --from/--to     run only runs n to m of the table above (default 1 to 14); the stores are built
#                   before run 3 if they are missing.
#   --keep-servers  leave the model servers running at the end (default: stop them).
#
# Resuming: run the same command again. A finished run is skipped, and an unfinished run continues with
# the questions that have no output yet. Each run writes its job log to <tree>/agentflow_benchmarks_<folder>.log.
# Time: with two A100 GPUs per server (the default, as in the paper) each run took 3.9 to 5.7 hours,
# about 61 hours for all 14; expect longer with one GPU per server.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

PAPER_STORE=no
FROM=1
TO=14
KEEP_SERVERS=no
while [ $# -gt 0 ]; do
    case "$1" in
        --paper-store) PAPER_STORE=yes; shift ;;
        --from) FROM="${2:?--from needs a number}"; shift 2 ;;
        --to) TO="${2:?--to needs a number}"; shift 2 ;;
        --keep-servers) KEEP_SERVERS=yes; shift ;;
        *) die "Unknown argument '$1'. Usage: bash experiments/run_all.sh [--paper-store] [--from <n>] [--to <n>] [--keep-servers]" ;;
    esac
done
[[ "$FROM" =~ ^[0-9]+$ && "$TO" =~ ^[0-9]+$ ]] && (( 1 <= FROM && FROM <= TO && TO <= 14 )) \
    || die "--from and --to must satisfy 1 <= from <= to <= 14."

STORE="$STORE_DIR/store.json"
STORE_SCORED="$STORE_DIR/store_scored.json"

# n | name | tree | label | options after the experiment settings
RUNS=(
    "1|Baseline|baseline|$BASELINE_LABEL|"
    "2|C0|plandb|$IR_LABEL|"
    "3|C_all run 1|plandb|$IR_LABEL|--tree-store $STORE --reuse-experiment all --reuse-run 1 --reuse-choice uniform --reuse-backtrack no"
    "4|C_all run 2|plandb|$IR_LABEL|--tree-store $STORE --reuse-experiment all --reuse-run 2 --reuse-choice uniform --reuse-backtrack no"
    "5|C_all_bt run 1|plandb|$IR_LABEL|--tree-store $STORE --reuse-experiment all --reuse-run 1 --reuse-choice uniform --reuse-backtrack yes"
    "6|C_all_bt run 2|plandb|$IR_LABEL|--tree-store $STORE --reuse-experiment all --reuse-run 2 --reuse-choice uniform --reuse-backtrack yes"
    "7|C_scheme1 run 1|plandb|$IR_LABEL|--tree-store $STORE_SCORED --reuse-experiment all --reuse-run 1 --reuse-choice scheme1 --reuse-backtrack no"
    "8|C_scheme1 run 2|plandb|$IR_LABEL|--tree-store $STORE_SCORED --reuse-experiment all --reuse-run 2 --reuse-choice scheme1 --reuse-backtrack no"
    "9|C_scheme1_bt run 1|plandb|$IR_LABEL|--tree-store $STORE_SCORED --reuse-experiment all --reuse-run 1 --reuse-choice scheme1 --reuse-backtrack yes"
    "10|C_scheme1_bt run 2|plandb|$IR_LABEL|--tree-store $STORE_SCORED --reuse-experiment all --reuse-run 2 --reuse-choice scheme1 --reuse-backtrack yes"
    "11|C_scheme2 run 1|plandb|$IR_LABEL|--tree-store $STORE_SCORED --reuse-experiment all --reuse-run 1 --reuse-choice scheme2 --reuse-backtrack no"
    "12|C_scheme2 run 2|plandb|$IR_LABEL|--tree-store $STORE_SCORED --reuse-experiment all --reuse-run 2 --reuse-choice scheme2 --reuse-backtrack no"
    "13|C_scheme2_bt run 1|plandb|$IR_LABEL|--tree-store $STORE_SCORED --reuse-experiment all --reuse-run 1 --reuse-choice scheme2 --reuse-backtrack yes"
    "14|C_scheme2_bt run 2|plandb|$IR_LABEL|--tree-store $STORE_SCORED --reuse-experiment all --reuse-run 2 --reuse-choice scheme2 --reuse-backtrack yes"
)

# The results folder run.sh writes to (the same naming as test/*/run.sh).
results_folder() {
    local label="$1" options="$2" folder experiment="" run="" choice=uniform backtrack=no
    folder="${label}${SETTING_SUFFIX}"
    [ -n "$options" ] || { echo "$folder"; return; }
    set -- $options
    while [ $# -gt 0 ]; do
        case "$1" in
            --reuse-experiment) experiment="$2" ;;
            --reuse-run) run="$2" ;;
            --reuse-choice) choice="$2" ;;
            --reuse-backtrack) backtrack="$2" ;;
        esac
        shift 2
    done
    folder="${folder}_${experiment}"
    if [ "$choice" != uniform ]; then folder="${folder}-${choice}"; fi
    if [ "$backtrack" = yes ]; then folder="${folder}-bt"; fi
    echo "${folder}-run${run}"
}

declare -A QUESTIONS=([aime24]=30 [amc23]=40 [gameof24]=300)
run_complete() {
    local tree_dir="$1" folder="$2" task
    for task in "${TASKS[@]}"; do
        [ "$(find "$tree_dir/test/$task/results/$folder" -maxdepth 1 -name 'output_*.json' 2> /dev/null | wc -l | tr -d ' ')" \
            -ge "${QUESTIONS[$task]}" ] || return 1
    done
}

stores_ready() {
    [ -f "$STORE" ] && [ -f "$STORE_SCORED" ]
}

echo "========================================================="
echo "PlanDB artifact: runs $FROM to $TO of 14"
echo "Store source: $([ "$PAPER_STORE" = yes ] && echo "the paper's stores (paper_data/stores)" || echo "built from the local C0")"
echo "Start: $(date '+%Y-%m-%d %H:%M:%S')"
echo "========================================================="

bash "$REPO_ROOT/serve/start_servers.sh"

for entry in "${RUNS[@]}"; do
    IFS='|' read -r n name tree label options <<< "$entry"
    (( n >= FROM && n <= TO )) || continue
    tree_dir=$([ "$tree" = plandb ] && echo "$PLANDB_DIR" || echo "$BASELINE_DIR")
    folder=$(results_folder "$label" "$options")

    if (( n >= 3 )) && ! stores_ready; then
        echo
        echo "=== Building the plan stores ==="
        if [ "$PAPER_STORE" = yes ]; then
            bash "$REPO_ROOT/experiments/build_stores.sh" --paper
        else
            run_complete "$PLANDB_DIR" "$C0_RESULTS_LABEL" \
                || die "C0 is not complete, so its store cannot be built. Run C0 first (bash experiments/run_all.sh --from 2 --to 2), or use --paper-store."
            bash "$REPO_ROOT/experiments/build_stores.sh"
        fi
    fi

    echo
    echo "=== Run $n of 14: $name ($folder) ==="
    if run_complete "$tree_dir" "$folder"; then
        echo "Already complete; skipped."
        continue
    fi
    # shellcheck disable=SC2086
    bash "$REPO_ROOT/experiments/run_benchmarks.sh" "$tree" "$label" "$folder" "${EXPERIMENT_OPTIONS[@]}" $options
done

if (( FROM <= 14 && TO >= 5 )); then
    echo
    echo "=== Check of the backtracking runs (offline triggers = triggers recorded at run time) ==="
    bash "$REPO_ROOT/experiments/check_backtracking.sh" || echo "The check reported a problem; see above."
fi

if [ "$KEEP_SERVERS" = no ]; then
    bash "$REPO_ROOT/serve/stop_servers.sh"
fi

echo
echo "========================================================="
echo "Runs $FROM to $TO finished: $(date '+%Y-%m-%d %H:%M:%S')"
echo "Analyze the results with: bash analysis/run_analysis.sh"
echo "========================================================="
