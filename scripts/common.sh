#!/bin/bash
# Shared setup for every script of the artifact; source it, do not run it.
#   - sets REPO_ROOT, PLANDB_DIR (AgentFlow with the IR and plan reuse) and BASELINE_DIR (AgentFlow
#     without the IR);
#   - reads config.sh (paths, GPUs) and, if present, api_keys.env (exported, so the tools find the keys);
#   - runs ENV_HOOK (for example "module load ...");
#   - defines die, require_file and activate_agentflow.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
case "$REPO_ROOT" in
    *" "*) echo "ERROR: the repository's path contains a space ($REPO_ROOT); test/*/run.sh does not support that. Move it." >&2; exit 1 ;;
esac
PLANDB_DIR="$REPO_ROOT/plandb"
BASELINE_DIR="$REPO_ROOT/baseline"

# Fixed by test/*/run.sh: the main planner is reached on 8001 as "qwen38-27b-planner", every other agent
# and tool on 8000 as "qwen38-27b". The names must differ: solve.py sends --base_url only to the
# components whose engine name equals the planner's.
AGENTS_PORT=8000
PLANNER_PORT=8001
AGENTS_MODEL_NAME="qwen38-27b"
PLANNER_MODEL_NAME="qwen38-27b-planner"
MODEL="Qwen/Qwen3.8-27B"

# Experiment settings of the paper: main planner temperature 0, frequency penalty 0, 8,192 output tokens.
PLANNER_TEMPERATURE=0
PLANNER_FREQUENCY_PENALTY=0
MAX_TOKENS=8192
EXPERIMENT_OPTIONS=(--planner-temperature "$PLANNER_TEMPERATURE" --planner-frequency-penalty "$PLANNER_FREQUENCY_PENALTY" --max-tokens "$MAX_TOKENS")
# Labels: run.sh appends _t0_fp0_mt8192 and, for the reuse runs, the experiment suffix (_all-run1, ...).
IR_LABEL="ir_reuse_local_qwen38"
BASELINE_LABEL="baseline_local_qwen38"
SETTING_SUFFIX="_t${PLANNER_TEMPERATURE}_fp${PLANNER_FREQUENCY_PENALTY}_mt${MAX_TOKENS}"
C0_RESULTS_LABEL="${IR_LABEL}${SETTING_SUFFIX}"            # C0's results folder; also names its store folder
BASELINE_RESULTS_LABEL="${BASELINE_LABEL}${SETTING_SUFFIX}"
STORE_DIR="$PLANDB_DIR/test/tree_reuse/$C0_RESULTS_LABEL"
TASKS=(aime24 amc23 gameof24)

die() {
    echo
    echo "ERROR: $*" >&2
    exit 1
}

if [ ! -f "$REPO_ROOT/config.sh" ]; then
    die "config.sh is missing. Create it first: cp \"$REPO_ROOT/config.example.sh\" \"$REPO_ROOT/config.sh\", then edit the paths."
fi
# shellcheck source=/dev/null
source "$REPO_ROOT/config.sh"

for var in AGENTFLOW_VENV VLLM_VENV ANALYSIS_VENV HF_HOME AGENTS_GPUS PLANNER_GPUS; do
    [ -n "${!var:-}" ] || die "$var is not set in config.sh."
done
for var in AGENTFLOW_VENV VLLM_VENV ANALYSIS_VENV HF_HOME; do
    case "${!var}" in
        /*) ;;
        *) die "$var in config.sh must be an absolute path (got '${!var}')." ;;
    esac
done
export HF_HOME

# API key of the Google search tool (optional; see api_keys.example.env). Exported, so it takes precedence
# over any agentflow/.env file.
if [ -f "$REPO_ROOT/api_keys.env" ]; then
    set -a
    # shellcheck source=/dev/null
    source "$REPO_ROOT/api_keys.env"
    set +a
fi

if [ -n "${ENV_HOOK:-}" ]; then
    eval "$ENV_HOOK" || die "ENV_HOOK failed: $ENV_HOOK"
fi

require_file() {
    [ -e "$1" ] || die "$1 is missing. $2"
}

# Activates the agents' environment for a code tree (plandb or baseline). run.sh starts solve.py with
# "uv run --no-sync python", which outside a uv project uses the active environment; PYTHONPATH makes
# "agentflow" resolve to the tree's own package (see <tree>/agentflow/__init__.py).
activate_agentflow() {
    local tree_dir="$1"
    require_file "$AGENTFLOW_VENV/bin/activate" "Build the agents' environment first: bash setup/setup_agentflow_env.sh"
    # shellcheck source=/dev/null
    source "$AGENTFLOW_VENV/bin/activate"
    export UV_PROJECT_ENVIRONMENT="$AGENTFLOW_VENV"
    export PYTHONPATH="$tree_dir${PYTHONPATH:+:$PYTHONPATH}"
    command -v uv > /dev/null || die "uv is not on PATH inside $AGENTFLOW_VENV (rerun setup/setup_agentflow_env.sh)."
}
