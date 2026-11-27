#!/bin/bash
# Builds every kind of plan store from C0's trajectories (plandb/test/<benchmark>/results/<C0 folder>),
# in plandb/test/tree_reuse/<C0 folder>/:
#
#   store.json            merged abstraction trees (one tree per abstract-query fingerprint; identical steps
#                         merge into one node). The uniform runs (C_uni, C_uni_bt) read it.
#                         tree_reuse/build_store.py; correctness from the offline scorer.
#   store_scored.json     store.json plus, on every node, the per-key totals N (visits), R (resolution) and
#                         E (final-answer correctness from the offline scorer, run_stats/offline_score.py)
#                         that scheme 1 and scheme 2 choose by. The scored runs (C_scheme1*, C_scheme2*) read it.
#   comparison_set.json   Q*, the questions whose C0 path passes a node with two or more children.
#                         Both written by tree_reuse/score_store.py.
#   store_bindings.json   the store with the REL/FUNC values of each step on its edge (build_store.py
#                         --bindings). None of the 14 runs reads it; it is built for completeness
#                         (use it with --reuse-bindings yes).
#
# Usage: bash experiments/build_stores.sh [--paper]
#   --paper   instead of building from the local C0, copy the stores built from the paper's C0
#             (paper_data/stores/), so the reuse runs walk exactly the paper's trees. The bindings store
#             is not part of the paper's data and is not copied.
# A store that already exists is kept (delete it to build it again). No GPU or model server is needed.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

FROM_PAPER=no
case "${1:-}" in
    "") ;;
    --paper) FROM_PAPER=yes ;;
    *) die "Usage: bash experiments/build_stores.sh [--paper]" ;;
esac

mkdir -p "$STORE_DIR"

if [ "$FROM_PAPER" = yes ]; then
    for f in store.json store_scored.json comparison_set.json; do
        if [ -f "$STORE_DIR/$f" ]; then
            echo "$STORE_DIR/$f exists; kept."
        else
            cp "$REPO_ROOT/paper_data/stores/$C0_RESULTS_LABEL/$f" "$STORE_DIR/$f"
            echo "Copied the paper's $f to $STORE_DIR/"
        fi
    done
    exit 0
fi

for task in "${TASKS[@]}"; do
    [ -d "$PLANDB_DIR/test/$task/results/$C0_RESULTS_LABEL" ] \
        || die "C0 has no results for $task in plandb/test/$task/results/$C0_RESULTS_LABEL: run C0 first (experiments/run_all.sh)."
done

activate_agentflow "$PLANDB_DIR"
cd "$PLANDB_DIR/test"

if [ -f "$STORE_DIR/store.json" ]; then
    echo "store.json exists; kept: $STORE_DIR/store.json"
else
    echo "Building store.json from C0..."
    python tree_reuse/build_store.py --label "$C0_RESULTS_LABEL"
fi

if [ -f "$STORE_DIR/store_scored.json" ] && [ -f "$STORE_DIR/comparison_set.json" ]; then
    echo "store_scored.json and comparison_set.json exist; kept."
elif [ -f "$STORE_DIR/store_scored.json" ] || [ -f "$STORE_DIR/comparison_set.json" ]; then
    die "Only one of store_scored.json and comparison_set.json exists in $STORE_DIR; remove it to score the store again."
else
    echo "Scoring the store (store_scored.json, comparison_set.json)..."
    python tree_reuse/score_store.py --label "$C0_RESULTS_LABEL"
fi

if [ -f "$STORE_DIR/store_bindings.json" ]; then
    echo "store_bindings.json exists; kept."
else
    echo "Building store_bindings.json (REL/FUNC values on the edges; not used by the 14 runs)..."
    python tree_reuse/build_store.py --label "$C0_RESULTS_LABEL" --bindings
fi

echo
echo "Stores are in $STORE_DIR"
