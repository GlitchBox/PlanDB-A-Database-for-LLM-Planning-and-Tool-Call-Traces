#!/bin/bash
# Named options shared by experiments/run_benchmarks.sh (which passes them on) and test/*/run.sh.
#
#   --planner-temperature <t>          temperature of the main planner (every other agent and tool uses 0)
#   --planner-frequency-penalty <fp>   frequency penalty of the main planner (every other agent and tool uses 0)
#   --max-tokens <n>                   output-token limit for query analysis, next step, verification and final output
#
# Source this file, then: parse_benchmark_options "$@" || <report "$BENCHMARK_OPTIONS_ERROR" and stop>
# On success it sets PLANNER_TEMPERATURE, PLANNER_FREQUENCY_PENALTY, MAX_TOKENS, and BENCHMARK_OPTIONS
# (the same options as an array, to pass on to another script).

BENCHMARK_OPTIONS_USAGE="--planner-temperature <t> --planner-frequency-penalty <fp> --max-tokens <n>"

parse_benchmark_options() {
    PLANNER_TEMPERATURE=""
    PLANNER_FREQUENCY_PENALTY=""
    MAX_TOKENS=""
    BENCHMARK_OPTIONS=()
    BENCHMARK_OPTIONS_ERROR=""

    while [ $# -gt 0 ]; do
        case "$1" in
            --planner-temperature|--planner-frequency-penalty|--max-tokens)
                if [ $# -lt 2 ]; then
                    BENCHMARK_OPTIONS_ERROR="$1 needs a value."
                    return 1
                fi
                case "$1" in
                    --planner-temperature) PLANNER_TEMPERATURE="$2" ;;
                    --planner-frequency-penalty) PLANNER_FREQUENCY_PENALTY="$2" ;;
                    --max-tokens) MAX_TOKENS="$2" ;;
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
    fi
    [ -z "$BENCHMARK_OPTIONS_ERROR" ] || return 1

    BENCHMARK_OPTIONS=(
        --planner-temperature "$PLANNER_TEMPERATURE"
        --planner-frequency-penalty "$PLANNER_FREQUENCY_PENALTY"
        --max-tokens "$MAX_TOKENS"
    )
}
