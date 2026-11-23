#!/bin/bash
# Unpacks the raw outputs of the paper's 14 runs (paper_data/runs/*.tar.xz) into paper_runs/, in the same
# layout as the repository: paper_runs/<baseline|plandb>/test/<benchmark>/{results,logs}/<results folder>/
# and the runs' job logs paper_runs/<baseline|plandb>/agentflow_benchmarks_<Slurm job id>.log.
# analysis/run_analysis.sh --paper-runs analyzes them (and calls this script if paper_runs/ is missing).
#
# Usage: bash analysis/unpack_paper_runs.sh [<target folder>]   (default: paper_runs/ in the repository)
# The archives are about 16 MB; unpacked, the runs take about 860 MB. The data are the files the runs wrote,
# unchanged (only macOS .DS_Store files were left out), so a few metadata fields and log lines still show
# the cluster's paths; the analysis does not read them.

set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET="${1:-$REPO_ROOT/paper_runs}"

mkdir -p "$TARGET"
for archive in "$REPO_ROOT"/paper_data/runs/*.tar.xz; do
    echo "Unpacking $(basename "$archive")"
    tar -xJf "$archive" -C "$TARGET"
done
echo "The paper's 14 runs are in $TARGET"
