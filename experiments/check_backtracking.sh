#!/bin/bash
# Checks the six backtracking runs: for every question on a tree, the failed forced steps found offline
# (tree_reuse/triggers.py, the same rules the walk uses: tool error or missing tool, verifier reply without
# output values, no requested output bound) must equal the failures the run recorded while it ran. A
# mismatch means backtracking did not see the step outcomes, and the run is not a valid test of
# backtracking. Also prints, per run and benchmark, how many questions met a trigger.
#
# Usage: bash experiments/check_backtracking.sh
# Writes analysis/output/backtracking_triggers.json. Runs that do not exist yet are skipped. No GPU needed.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

activate_agentflow "$PLANDB_DIR"
runs=()
for suffix in all-bt-run1 all-bt-run2 all-scheme1-bt-run1 all-scheme1-bt-run2 all-scheme2-bt-run1 all-scheme2-bt-run2; do
    folder="${C0_RESULTS_LABEL}_${suffix}"
    if [ -d "$PLANDB_DIR/test/aime24/results/$folder" ]; then
        runs+=(--run "$folder")
    fi
done
[ ${#runs[@]} -gt 0 ] || { echo "No backtracking run yet; nothing to check."; exit 0; }

mkdir -p "$REPO_ROOT/analysis/output"
out="$REPO_ROOT/analysis/output/backtracking_triggers.json"
cd "$PLANDB_DIR/test"
report=$(python tree_reuse/triggers.py "${runs[@]}" --out "$out")
echo "$report"
if grep -q "offline failures differ from the recorded ones" <<< "$report"; then
    echo "MISMATCH: some recorded failures differ from the offline ones (details in $out)."
    exit 1
fi
echo "OK: in every backtracking run, the failures recorded at run time equal the offline ones."
