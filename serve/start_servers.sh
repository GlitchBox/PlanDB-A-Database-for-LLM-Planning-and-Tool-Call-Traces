#!/bin/bash
# Starts both Qwen3.8-27B servers (planner on 8001, agents on 8000), waits until each answers, and checks
# that each serves the expected model name. Servers that are already up are reused.
#
# Usage: bash serve/start_servers.sh

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

command -v curl > /dev/null || die "curl is not installed."

server_up() {
    curl -s --fail "http://localhost:$1/v1/models" > /dev/null 2>&1
}

wait_for_server() {
    local port="$1" name="$2" elapsed=0
    echo "Waiting for the $name server on port $port (loading the weights takes several minutes)..."
    until server_up "$port"; do
        (( elapsed >= SERVER_TIMEOUT )) && die "The $name server did not become ready on port $port within ${SERVER_TIMEOUT} s; see logs/vllm_${port}.log."
        sleep 10
        elapsed=$((elapsed + 10))
        (( elapsed % 60 == 0 )) && echo "  still waiting for the $name server... ${elapsed} s"
    done
    echo "The $name server is ready on port $port."
}

check_served_model() {
    local port="$1" model="$2"
    curl -s --fail "http://localhost:${port}/v1/models" | grep -q "\"id\":\"$model\"" \
        || die "The server on port $port does not serve $model (another process on that port?)."
}

for role in planner agents; do
    port=$([ "$role" = planner ] && echo "$PLANNER_PORT" || echo "$AGENTS_PORT")
    if server_up "$port"; then
        echo "A server already answers on port $port; reusing it."
    else
        bash "$REPO_ROOT/serve/serve_model.sh" "$role"
    fi
done

wait_for_server "$PLANNER_PORT" planner
wait_for_server "$AGENTS_PORT" agents
check_served_model "$PLANNER_PORT" "$PLANNER_MODEL_NAME"
check_served_model "$AGENTS_PORT" "$AGENTS_MODEL_NAME"

echo
echo "Both servers are ready:"
echo "  Planner: $PLANNER_MODEL_NAME at http://localhost:${PLANNER_PORT}/v1"
echo "  Agents : $AGENTS_MODEL_NAME at http://localhost:${AGENTS_PORT}/v1"
