#!/bin/bash
# Builds the analysis environment (ANALYSIS_VENV in config.sh): the Qwen3.8 tokenizer (transformers,
# tokenizers, jinja2 for the chat template) for the token counts, and matplotlib for the figure. The
# other analysis scripts use the Python standard library only. No GPU is needed, and the analysis can run
# on another machine than the experiments (copy the repository with its results).
#
# Usage: bash setup/setup_analysis_env.sh
# The token counts load the tokenizer of Qwen/Qwen3.8-27B from HF_HOME; setup_vllm_env.sh downloads it
# with the weights. On a machine without the weights, this script downloads only the tokenizer files.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

command -v uv > /dev/null || { [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"; } \
    || die "uv is not installed: run setup/setup_agentflow_env.sh first, or install uv (https://docs.astral.sh/uv/)."

echo "Analysis environment: $ANALYSIS_VENV"
if [ ! -f "$ANALYSIS_VENV/bin/activate" ]; then
    uv venv -p "${PYTHON311:-3.11}" "$ANALYSIS_VENV"
fi
# shellcheck source=/dev/null
source "$ANALYSIS_VENV/bin/activate"
uv pip install transformers tokenizers jinja2 matplotlib "huggingface_hub[cli]"

mkdir -p "$HF_HOME"
echo "Loading the tokenizer of $MODEL (downloads its small files if they are not in $HF_HOME yet)..."
python - "$MODEL" <<'EOF'
import sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[1])
print("  tokenizer:", type(tok).__name__, "vocabulary", len(tok))
EOF

echo
echo "Analysis environment is ready: $ANALYSIS_VENV"
