#!/bin/bash
# Stops both vLLM servers started by serve_model.sh / start_servers.sh (their tmux sessions).
#
# Usage: bash serve/stop_servers.sh

set -uo pipefail

for session in plandb_vllm_planner plandb_vllm_agents; do
    if tmux has-session -t "$session" 2> /dev/null; then
        # Ctrl+C lets vLLM shut down and free the GPUs, then the session is closed.
        tmux send-keys -t "${session}:0" C-c
        sleep 10
        tmux kill-session -t "$session" 2> /dev/null
        echo "Stopped $session."
    else
        echo "$session is not running."
    fi
done
