#!/bin/bash
# Builds the agents' virtual environment (AGENTFLOW_VENV in config.sh): Python 3.11 with the packages
# AgentFlow needs to run the benchmarks, the IR and the plan store. Both code trees (plandb/ and
# baseline/) run from this one environment; nothing is installed in editable mode.
#
# Usage: bash setup/setup_agentflow_env.sh
# Needs internet access; no GPU is needed. Takes about 10 minutes.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

# uv creates the environment and installs the packages (it can also download Python 3.11).
if ! command -v uv > /dev/null; then
    echo "uv is not installed; installing it for this user with pip..."
    python3 -m pip install --user uv || die "Could not install uv. Install it (https://docs.astral.sh/uv/) and rerun."
    export PATH="$HOME/.local/bin:$PATH"
    command -v uv > /dev/null || die "uv was installed but is not on PATH; add ~/.local/bin to PATH and rerun."
fi

echo "Agents' environment: $AGENTFLOW_VENV"
if [ ! -f "$AGENTFLOW_VENV/bin/activate" ]; then
    uv venv -p "${PYTHON311:-3.11}" "$AGENTFLOW_VENV"
fi
# shellcheck source=/dev/null
source "$AGENTFLOW_VENV/bin/activate"
python -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version' \
    || die "$AGENTFLOW_VENV does not run Python 3.11; remove it and rerun (or set PYTHON311 in config.sh)."

uv pip install -r "$REPO_ROOT/setup/requirements_agentflow.txt"

# The versions AgentFlow's GPU setup installed (scripts/setup_stable_gpu.sh in AgentFlow). The agents talk
# to the model servers over HTTP; the vllm package is imported by AgentFlow's vLLM engine module, but the
# model itself is served from the separate environment of setup_vllm_env.sh.
uv pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install transformers==4.53.3 vllm==0.9.2

# The Wikipedia search tool ranks the passages of the pages it reads with a local embedding model
# (sentence-transformers/all-mpnet-base-v2, about 0.4 GB; no API key). Download it to HF_HOME now, so the
# runs do not download it when the tool is first called.
echo
echo "Downloading the Wikipedia tool's embedding model to $HF_HOME..."
python -c 'from sentence_transformers import SentenceTransformer; SentenceTransformer("sentence-transformers/all-mpnet-base-v2"); print("  ok: sentence-transformers/all-mpnet-base-v2")' \
    || die "Could not load sentence-transformers/all-mpnet-base-v2; see the error above."

echo
echo "Checking that both code trees import..."
for tree in "$PLANDB_DIR" "$BASELINE_DIR"; do
    (cd "$tree/test" && PYTHONPATH="$tree" python -c '
import agentflow.agentflow.models.planner, agentflow.agentflow.models.executor, agentflow.agentflow.models.verifier
import agentflow.models.initializer
print("  ok:", agentflow.__file__)') || die "The code in $tree does not import; see the error above."
done
(cd "$PLANDB_DIR/test" && PYTHONPATH="$PLANDB_DIR" python -c 'import agentflow.models.ir.reuse; print("  ok: plan store (agentflow.models.ir.reuse)")') \
    || die "The plan store module does not import; see the error above."

echo
echo "Agents' environment is ready: $AGENTFLOW_VENV"
echo "Optional check, the unit tests of the IR and the plan store:"
echo "  (cd plandb && PYTHONPATH=\$PWD $AGENTFLOW_VENV/bin/python -m pytest -q tests)"
