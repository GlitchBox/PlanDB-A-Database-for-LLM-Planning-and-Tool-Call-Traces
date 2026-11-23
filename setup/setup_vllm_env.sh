#!/bin/bash
# Builds the environment that serves Qwen3.8-27B (VLLM_VENV in config.sh) and downloads the model's full
# BF16 weights (about 56 GB) to HF_HOME.
#   - vLLM is pinned to 0.26.0, the version the paper's runs used.
#   - The agents' environment pins vLLM 0.9.2, which cannot load Qwen3.8, so serving uses its own
#     environment. The agents reach the servers over HTTP, so the two environments share no packages.
#   - The weights are Apache-2.0 and not gated: no Hugging Face token is needed.
#
# Usage: bash setup/setup_vllm_env.sh
# Needs internet access; no GPU is needed. The NVIDIA driver of the GPU machine must support the CUDA
# version that the script prints at the end (check with nvidia-smi).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../scripts/common.sh"

VLLM_VERSION="0.26.0"

command -v uv > /dev/null || { [ -x "$HOME/.local/bin/uv" ] && export PATH="$HOME/.local/bin:$PATH"; } \
    || die "uv is not installed: run setup/setup_agentflow_env.sh first, or install uv (https://docs.astral.sh/uv/)."

echo "Model        : $MODEL"
echo "vLLM version : $VLLM_VERSION"
echo "Serving venv : $VLLM_VENV"
echo "HF_HOME      : $HF_HOME"

if [ ! -f "$VLLM_VENV/bin/activate" ]; then
    uv venv -p "${PYTHON311:-3.11}" "$VLLM_VENV"
fi
# shellcheck source=/dev/null
source "$VLLM_VENV/bin/activate"

uv pip install "vllm==$VLLM_VERSION" "huggingface_hub[cli]"

mkdir -p "$HF_HOME"
echo "Downloading $MODEL to $HF_HOME..."
if command -v hf > /dev/null; then
    hf download "$MODEL"
else
    huggingface-cli download "$MODEL"
fi

echo
echo "Installed versions:"
python -c "import vllm, torch, transformers; print('vllm', vllm.__version__); print('torch', torch.__version__, '(CUDA', torch.version.cuda, ')'); print('transformers', transformers.__version__)"
echo
echo "Serving environment is ready: $VLLM_VENV"
