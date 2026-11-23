#!/bin/bash
# Named options shared by experiments/run_benchmarks.sh (which passes them on) and test/*/run.sh.
#
#   --planner-temperature <t>          temperature of the main planner (every other agent and tool uses 0)
#   --planner-frequency-penalty <fp>   frequency penalty of the main planner (every other agent and tool uses 0)
#   --max-tokens <n>                   output-token limit for query analysis, next step, verification and final output
#
# Tree reuse (optional; all three together):
#   --tree-store <file>                merged store of abstraction trees to reuse (read-only)
#   --reuse-experiment <own|other|all> own: each question follows only its own path; other: only other questions' paths;
#                                      all: both
#   --reuse-run <n>                    run number (with the question, it seeds the choices at the nodes);
#                                      run.sh adds _<experiment>-run<n> to the label
#   --reuse-bindings <yes|no>          optional (default no): yes for a store built with bindings (build_store.py
#                                      --bindings); must match the store; run.sh then adds _<experiment>-bind-run<n>
#   --reuse-choice <uniform|scheme1|scheme2>
#                                      optional (default uniform): how a usable child is chosen; scheme1 and scheme2
#                                      choose by score and need a scored store (tree_reuse/score_store.py); run.sh
#                                      then adds _<experiment>-<choice>-run<n>
#   --reuse-backtrack <yes|no>         optional (default no): yes backtracks when a forced step fails or a node has no
#                                      usable child (the backtracking experiment); run.sh then adds -bt before -run<n>
#
# Source this file, then: parse_benchmark_options "$@" || <report "$BENCHMARK_OPTIONS_ERROR" and stop>
# On success it sets PLANNER_TEMPERATURE, PLANNER_FREQUENCY_PENALTY, MAX_TOKENS, TREE_STORE (an absolute
# path, or empty), REUSE_EXPERIMENT, REUSE_RUN, REUSE_BINDINGS (yes or no), REUSE_CHOICE, REUSE_BACKTRACK (yes or no), and BENCHMARK_OPTIONS (the
# same options as an array, to pass on to another script).

BENCHMARK_OPTIONS_USAGE="--planner-temperature <t> --planner-frequency-penalty <fp> --max-tokens <n> [--tree-store <file> --reuse-experiment <own|other|all> --reuse-run <n> [--reuse-bindings <yes|no>] [--reuse-choice <uniform|scheme1|scheme2>] [--reuse-backtrack <yes|no>]]"

parse_benchmark_options() {
    PLANNER_TEMPERATURE=""
    PLANNER_FREQUENCY_PENALTY=""
    MAX_TOKENS=""
    TREE_STORE=""
    REUSE_EXPERIMENT=""
    REUSE_RUN=""
    REUSE_BINDINGS=""
    REUSE_CHOICE=""
    REUSE_BACKTRACK=""
    BENCHMARK_OPTIONS=()
    BENCHMARK_OPTIONS_ERROR=""

    while [ $# -gt 0 ]; do
        case "$1" in
            --planner-temperature|--planner-frequency-penalty|--max-tokens|--tree-store|--reuse-experiment|--reuse-run|--reuse-bindings|--reuse-choice|--reuse-backtrack)
                if [ $# -lt 2 ]; then
                    BENCHMARK_OPTIONS_ERROR="$1 needs a value."
                    return 1
                fi
                case "$1" in
                    --planner-temperature) PLANNER_TEMPERATURE="$2" ;;
                    --planner-frequency-penalty) PLANNER_FREQUENCY_PENALTY="$2" ;;
                    --max-tokens) MAX_TOKENS="$2" ;;
                    --tree-store) TREE_STORE="$2" ;;
                    --reuse-experiment) REUSE_EXPERIMENT="$2" ;;
                    --reuse-run) REUSE_RUN="$2" ;;
                    --reuse-bindings) REUSE_BINDINGS="$2" ;;
                    --reuse-choice) REUSE_CHOICE="$2" ;;
                    --reuse-backtrack) REUSE_BACKTRACK="$2" ;;
                esac
                shift 2
                ;;
            *)
                BENCHMARK_OPTIONS_ERROR="Unknown argument '$1'."
                return 1
                ;;
        esac
    done

    if [ -z "$PLANNER_TEMPERATURE" ]; then
        BENCHMARK_OPTIONS_ERROR="--planner-temperature is required."
    elif [ -z "$PLANNER_FREQUENCY_PENALTY" ]; then
        BENCHMARK_OPTIONS_ERROR="--planner-frequency-penalty is required."
    elif [ -z "$MAX_TOKENS" ]; then
        BENCHMARK_OPTIONS_ERROR="--max-tokens is required."
    elif ! [[ "$PLANNER_TEMPERATURE" =~ ^-?[0-9]+(\.[0-9]+)?$ ]]; then
        BENCHMARK_OPTIONS_ERROR="--planner-temperature '$PLANNER_TEMPERATURE' is not a number."
    elif ! [[ "$PLANNER_FREQUENCY_PENALTY" =~ ^-?[0-9]+(\.[0-9]+)?$ ]]; then
        BENCHMARK_OPTIONS_ERROR="--planner-frequency-penalty '$PLANNER_FREQUENCY_PENALTY' is not a number."
    elif ! [[ "$MAX_TOKENS" =~ ^[1-9][0-9]*$ ]]; then
        BENCHMARK_OPTIONS_ERROR="--max-tokens '$MAX_TOKENS' is not a positive integer."
    elif [ -n "$TREE_STORE$REUSE_EXPERIMENT$REUSE_RUN" ] \
        && { [ -z "$TREE_STORE" ] || [ -z "$REUSE_EXPERIMENT" ] || [ -z "$REUSE_RUN" ]; }; then
        BENCHMARK_OPTIONS_ERROR="--tree-store, --reuse-experiment and --reuse-run go together."
    elif [ -n "$TREE_STORE" ] && [ ! -f "$TREE_STORE" ]; then
        BENCHMARK_OPTIONS_ERROR="--tree-store '$TREE_STORE' is not a file."
    elif [ -n "$TREE_STORE" ] && ! [[ "$REUSE_EXPERIMENT" =~ ^(own|other|all)$ ]]; then
        BENCHMARK_OPTIONS_ERROR="--reuse-experiment '$REUSE_EXPERIMENT' is not own, other or all."
    elif [ -n "$TREE_STORE" ] && ! [[ "$REUSE_RUN" =~ ^[1-9][0-9]*$ ]]; then
        BENCHMARK_OPTIONS_ERROR="--reuse-run '$REUSE_RUN' is not a positive integer."
    elif [ -n "$REUSE_BINDINGS" ] && [ -z "$TREE_STORE" ]; then
        BENCHMARK_OPTIONS_ERROR="--reuse-bindings needs --tree-store."
    elif [ -n "$REUSE_BINDINGS" ] && ! [[ "$REUSE_BINDINGS" =~ ^(yes|no)$ ]]; then
        BENCHMARK_OPTIONS_ERROR="--reuse-bindings '$REUSE_BINDINGS' is not yes or no."
    elif [ -n "$REUSE_CHOICE" ] && [ -z "$TREE_STORE" ]; then
        BENCHMARK_OPTIONS_ERROR="--reuse-choice needs --tree-store."
    elif [ -n "$REUSE_CHOICE" ] && ! [[ "$REUSE_CHOICE" =~ ^(uniform|scheme1|scheme2)$ ]]; then
        BENCHMARK_OPTIONS_ERROR="--reuse-choice '$REUSE_CHOICE' is not uniform, scheme1 or scheme2."
    elif [ -n "$REUSE_BACKTRACK" ] && [ -z "$TREE_STORE" ]; then
        BENCHMARK_OPTIONS_ERROR="--reuse-backtrack needs --tree-store."
    elif [ -n "$REUSE_BACKTRACK" ] && ! [[ "$REUSE_BACKTRACK" =~ ^(yes|no)$ ]]; then
        BENCHMARK_OPTIONS_ERROR="--reuse-backtrack '$REUSE_BACKTRACK' is not yes or no."
    elif [ -n "$TREE_STORE" ] && [ "${REUSE_CHOICE:-uniform}" != uniform ] \
        && [[ "$(head -c 4096 "$TREE_STORE")" != *'"scoring": {'* ]]; then
        # score_store.py writes '"scoring": {' near the top of the scored store.
        BENCHMARK_OPTIONS_ERROR="--reuse-choice $REUSE_CHOICE needs a scored store (tree_reuse/score_store.py), not '$TREE_STORE'."
    elif [ -n "$TREE_STORE" ]; then
        # build_store.py writes the flag as '"bindings": true' (or false) near the top of the store.
        local store_bindings=no store_head
        store_head=$(head -c 4096 "$TREE_STORE")
        [[ "$store_head" == *'"bindings": true'* ]] && store_bindings=yes
        if [ "${REUSE_BINDINGS:-no}" != "$store_bindings" ]; then
            BENCHMARK_OPTIONS_ERROR="--reuse-bindings ${REUSE_BINDINGS:-no} does not match --tree-store '$TREE_STORE' (built with bindings: $store_bindings)."
        fi
    fi
    [ -z "$BENCHMARK_OPTIONS_ERROR" ] || return 1
    [ -n "$TREE_STORE" ] && REUSE_BINDINGS="${REUSE_BINDINGS:-no}" && REUSE_CHOICE="${REUSE_CHOICE:-uniform}" \
        && REUSE_BACKTRACK="${REUSE_BACKTRACK:-no}"
    # Absolute, since the launchers change directory before solve.py reads it.
    if [ -n "$TREE_STORE" ]; then
        TREE_STORE="$(cd "$(dirname "$TREE_STORE")" && pwd)/$(basename "$TREE_STORE")"
    fi

    BENCHMARK_OPTIONS=(
        --planner-temperature "$PLANNER_TEMPERATURE"
        --planner-frequency-penalty "$PLANNER_FREQUENCY_PENALTY"
        --max-tokens "$MAX_TOKENS"
    )
    if [ -n "$TREE_STORE" ]; then
        BENCHMARK_OPTIONS+=(--tree-store "$TREE_STORE" --reuse-experiment "$REUSE_EXPERIMENT" --reuse-run "$REUSE_RUN" --reuse-backtrack "$REUSE_BACKTRACK" \
            --reuse-choice "$REUSE_CHOICE" --reuse-bindings "$REUSE_BINDINGS")
    fi
}
