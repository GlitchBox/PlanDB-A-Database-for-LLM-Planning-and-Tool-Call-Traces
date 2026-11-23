#!/bin/bash
# Launches one vLLM server of Qwen3.8-27B (full BF16 weights) in a detached tmux session.
#
#   bash serve/serve_model.sh planner   main planner: port 8001, served as "qwen38-27b-planner", GPUs PLANNER_GPUS
#   bash serve/serve_model.sh agents    every other agent and the tools (fixed planner, verifier, executor,
#                                       generalist, Python and Wikipedia tools): port 8000, served as
#                                       "qwen38-27b", GPUs AGENTS_GPUS
#
# The tensor parallel size is the number of GPUs listed in config.sh (two per server by default, as in the
# paper). Context length MAX_MODEL_LEN (32K)
# instead of Qwen3.8's native 262K, which would size the KV cache for the full context. At most
# MAX_NUM_SEQS (256) concurrent sequences: Qwen3.8 is a hybrid (linear-attention) model and every running
# sequence holds one Mamba state block; vLLM's default of 1024 sequences can need more blocks than fit
# (on one 80 GB GPU only 622 did). The benchmarks send about four requests at a time.
# --reasoning-parser qwen3 keeps any reasoning out of message.content; thinking itself is off, because
# AgentFlow's vLLM engine sends chat_template_kwargs enable_thinking=false with every request.
#
# The server's output goes to logs/vllm_<port>.log. start_servers.sh launches both servers and waits for
# them; stop_servers.sh stops them.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

case "${1:-}" in
    planner) SERVED_MODEL_NAME="$PLANNER_MODEL_NAME"; PORT=$PLANNER_PORT; GPUS="$PLANNER_GPUS"; TMUX_SESSION="plandb_vllm_planner" ;;
    agents)  SERVED_MODEL_NAME="$AGENTS_MODEL_NAME";  PORT=$AGENTS_PORT;  GPUS="$AGENTS_GPUS";  TMUX_SESSION="plandb_vllm_agents" ;;
    *) die "Usage: bash serve/serve_model.sh <planner|agents>" ;;
esac

TP=$(echo "$GPUS" | tr ',' '\n' | grep -c .)
require_file "$VLLM_VENV/bin/activate" "Build the serving environment first: bash setup/setup_vllm_env.sh"
command -v tmux > /dev/null || die "tmux is not installed (the servers run in tmux sessions)."
if tmux has-session -t "$TMUX_SESSION" 2> /dev/null; then
    die "tmux session $TMUX_SESSION already exists (a server is running?). Stop it with: bash serve/stop_servers.sh"
fi

mkdir -p "$REPO_ROOT/logs"
LOG_FILE="$REPO_ROOT/logs/vllm_${PORT}.log"

echo "Launching $MODEL as $SERVED_MODEL_NAME"
echo "  Port: $PORT"
echo "  GPUs: $GPUS (tensor parallel size $TP)"
echo "  Max model length: $MAX_MODEL_LEN"
echo "  Max concurrent sequences: $MAX_NUM_SEQS"
echo "  Serving venv: $VLLM_VENV"
echo "  HF_HOME: $HF_HOME"
echo "  Log file: $LOG_FILE"

CMD_START="
    ${ENV_HOOK:+$ENV_HOOK;}
    source \"$VLLM_VENV/bin/activate\";
    export CUDA_VISIBLE_DEVICES=$GPUS;
    export HF_HOME=\"$HF_HOME\";
    echo '--- Starting $MODEL on port $PORT with TP=$TP ---';
    vllm serve \"$MODEL\" \
        --served-model-name \"$SERVED_MODEL_NAME\" \
        --host 0.0.0.0 \
        --port $PORT \
        --tensor-parallel-size $TP \
        --max-model-len $MAX_MODEL_LEN \
        --max-num-seqs $MAX_NUM_SEQS \
        --gpu-memory-utilization $GPU_MEMORY_UTILIZATION \
        --reasoning-parser qwen3 2>&1 | tee \"$LOG_FILE\"
"

tmux new-session -d -s "$TMUX_SESSION"
tmux send-keys -t "${TMUX_SESSION}:0" "$CMD_START" C-m

echo "Launched in tmux session '$TMUX_SESSION' (view: tmux attach -t $TMUX_SESSION; detach: Ctrl+B, then D)."
