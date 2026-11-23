#!/bin/bash

# Configuration
TASK="gameof24"
THREADS=4
DATA_FILE_NAME="data.json"
# Usage: bash run.sh [label] --planner-temperature <t> --planner-frequency-penalty <fp> --max-tokens <n>
LABEL="qwen38-27b-local"
if [ -n "${1:-}" ] && [ "${1#-}" = "$1" ]; then
    LABEL="$1"
    shift
fi
# Sampling for the main planner only; every other agent and tool uses 0.
source "$(dirname "${BASH_SOURCE[0]}")/../benchmark_options.sh" \
    || { echo "Could not read benchmark_options.sh"; exit 1; }
parse_benchmark_options "$@" \
    || { echo "$BENCHMARK_OPTIONS_ERROR Usage: bash run.sh [label] $BENCHMARK_OPTIONS_USAGE"; exit 1; }
# Logs and results are kept per setting, so runs with different values never share outputs.
LABEL="${LABEL}_t$(printf '%g' "$PLANNER_TEMPERATURE")_fp$(printf '%g' "$PLANNER_FREQUENCY_PENALTY")_mt${MAX_TOKENS}"
# With tree reuse, the label also names the experiment, the bindings and the run (e.g. _other-run1,
# _all-bind-run2), a scored choice (e.g. _all-scheme1-run1) and backtracking (e.g. _all-scheme1-bt-run1).
if [ -n "$TREE_STORE" ]; then
    LABEL="${LABEL}_${REUSE_EXPERIMENT}$([ "$REUSE_BINDINGS" = yes ] && echo -bind)$([ "$REUSE_CHOICE" != uniform ] && echo "-$REUSE_CHOICE")$([ "$REUSE_BACKTRACK" = yes ] && echo -bt)-run${REUSE_RUN}"
fi

MODELS=(
    "8001:vllm-qwen38-27b-planner,qwen38-27b-local,\
Base_Generator_Tool|Python_Coder_Tool|Google_Search_Tool|Wikipedia_Search_Tool,\
vllm-qwen38-27b|vllm-qwen38-27b|Default|vllm-qwen38-27b,\
trainable|vllm-qwen38-27b|vllm-qwen38-27b|vllm-qwen38-27b"
#     ":dashscope-qwen2.5-7b-instruct,Qwen2.5-7b-naive,\
# Base_Generator_Tool|Python_Coder_Tool|Google_Search_Tool|Wikipedia_Search_Tool,\
# dashscope-qwen2.5-7b-instruct|dashscope-qwen2.5-7b-instruct|Default|Default,\
# trainable|dashscope|dashscope|dashscope"
)

# Get the directory where this script is located
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Set project directory to parent (test/ folder)
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd $PROJECT_DIR

# Loop through all models
for MODEL_SPEC in "${MODELS[@]}"; do
    # Parse model specification
    PORT=$(echo "$MODEL_SPEC" | cut -d":" -f1)
    REST=$(echo "$MODEL_SPEC" | cut -d":" -f2-)
    IFS="," read -r LLM _UNUSED_LABEL ENABLED_TOOLS_RAW TOOL_ENGINE_RAW MODEL_ENGINE_RAW <<< "$REST"
    ENABLED_TOOLS=$(echo "$ENABLED_TOOLS_RAW" | tr "|" ",")
    TOOL_ENGINE=$(echo "$TOOL_ENGINE_RAW" | tr "|" ",")
    MODEL_ENGINE=$(echo "$MODEL_ENGINE_RAW" | tr "|" ",")
    [ -z "$MODEL_ENGINE" ] && MODEL_ENGINE="trainable,vllm-qwen38-27b,vllm-qwen38-27b,vllm-qwen38-27b"
    
    if [ -n "$PORT" ]; then
        BASE_URL="http://localhost:${PORT}/v1"
        USE_BASE_URL=true
    else
        BASE_URL=""
        USE_BASE_URL=false
    fi

    echo "========================================"
    echo "MODEL: $LLM"
    echo "LABEL: $LABEL"
    echo "TASK: $TASK"
    echo "PLANNER TEMPERATURE: $PLANNER_TEMPERATURE"
    echo "PLANNER FREQUENCY PENALTY: $PLANNER_FREQUENCY_PENALTY"
    echo "MAX TOKENS: $MAX_TOKENS"
    echo "TREE STORE: ${TREE_STORE:-none}${TREE_STORE:+ (experiment $REUSE_EXPERIMENT, bindings $REUSE_BINDINGS, choice $REUSE_CHOICE, backtrack $REUSE_BACKTRACK, run $REUSE_RUN)}"
    echo "========================================"

    DATA_FILE="$TASK/data/$DATA_FILE_NAME"
    LOG_DIR="$TASK/logs/$LABEL"
    OUT_DIR="$TASK/results/$LABEL"
    CACHE_DIR="$TASK/cache"

    mkdir -p "$LOG_DIR"
    mkdir -p "$OUT_DIR"

    # Define indices based on task
    # INDICES=($(seq 0 99))
    INDICES=($(seq 0 299))

    # Skip already completed indices
    new_indices=()
    for i in "${INDICES[@]}"; do
        if [ ! -f "$OUT_DIR/output_$i.json" ]; then
            new_indices+=($i)
        fi
    done
    indices=("${new_indices[@]}")

    if [ ${#indices[@]} -eq 0 ]; then
        echo "All subtasks completed for $TASK with $LABEL."
    else
        run_task() {
            local i=$1
            if [ "$USE_BASE_URL" = true ]; then
                uv run --no-sync python solve.py --index $i --task "$TASK" --data_file "$DATA_FILE" --llm_engine_name "$LLM" --root_cache_dir "$CACHE_DIR" --output_json_dir "$OUT_DIR" --output_types direct --enabled_tools "$ENABLED_TOOLS" --tool_engine "$TOOL_ENGINE" --model_engine "$MODEL_ENGINE" --max_time 720 --max_steps 10 --planner_temperature "$PLANNER_TEMPERATURE" --planner_frequency_penalty "$PLANNER_FREQUENCY_PENALTY" --max_tokens "$MAX_TOKENS" ${TREE_STORE:+--tree_store "$TREE_STORE" --reuse_experiment "$REUSE_EXPERIMENT" --reuse_run "$REUSE_RUN" --reuse_bindings "$REUSE_BINDINGS" --reuse_choice "$REUSE_CHOICE" --reuse_backtrack "$REUSE_BACKTRACK"} --base_url "$BASE_URL" 2>&1 | tee "$LOG_DIR/$i.log"
            else
                uv run --no-sync python solve.py --index $i --task "$TASK" --data_file "$DATA_FILE" --llm_engine_name "$LLM" --root_cache_dir "$CACHE_DIR" --output_json_dir "$OUT_DIR" --output_types direct --enabled_tools "$ENABLED_TOOLS" --tool_engine "$TOOL_ENGINE" --model_engine "$MODEL_ENGINE" --max_time 720 --max_steps 10 --planner_temperature "$PLANNER_TEMPERATURE" --planner_frequency_penalty "$PLANNER_FREQUENCY_PENALTY" --max_tokens "$MAX_TOKENS" ${TREE_STORE:+--tree_store "$TREE_STORE" --reuse_experiment "$REUSE_EXPERIMENT" --reuse_run "$REUSE_RUN" --reuse_bindings "$REUSE_BINDINGS" --reuse_choice "$REUSE_CHOICE" --reuse_backtrack "$REUSE_BACKTRACK"} 2>&1 | tee "$LOG_DIR/$i.log"
            fi
        }
        export -f run_task
        export TASK DATA_FILE LOG_DIR OUT_DIR CACHE_DIR LLM ENABLED_TOOLS TOOL_ENGINE MODEL_ENGINE BASE_URL USE_BASE_URL PLANNER_TEMPERATURE PLANNER_FREQUENCY_PENALTY MAX_TOKENS TREE_STORE REUSE_EXPERIMENT REUSE_RUN REUSE_BINDINGS REUSE_CHOICE REUSE_BACKTRACK
        parallel -j $THREADS run_task ::: "${indices[@]}"
    fi

    # Scores: AgentFlow's LLM judge (calculate_score_unified.py) is not used. The answers are scored
    # offline, without an LLM, by plandb/test/run_stats/offline_score.py and verdicts.py (see README.md).
done
