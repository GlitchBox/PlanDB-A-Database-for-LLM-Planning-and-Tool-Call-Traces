# Configuration of the artifact. Copy this file to config.sh and edit it:
#     cp config.example.sh config.sh
# Every script sources config.sh (scripts/common.sh). REPO_ROOT is the folder of this repository; it is
# set before this file is read, so paths below may use it. Relative paths are not allowed: use absolute
# paths or paths built from REPO_ROOT or HOME.

# ---------------------------------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------------------------------

# Virtual environment of the agents (AgentFlow with and without the IR; Python 3.11).
AGENTFLOW_VENV="$REPO_ROOT/envs/agentflow"

# Virtual environment that serves Qwen3.8-27B with vLLM 0.26.0 (separate, because the agents'
# environment pins vLLM 0.9.2, as per the original AgentFlow implementation, which cannot load Qwen3.8).
VLLM_VENV="$REPO_ROOT/envs/vllm"

# Virtual environment of the analysis (the tokenizer for the token counts).
ANALYSIS_VENV="$REPO_ROOT/envs/analysis"

# Hugging Face cache: the model weights (about 56 GB) and the tokenizer that the token counts use.
# Choose a disk with enough free space.
HF_HOME="$REPO_ROOT/hf_cache"

# Python 3.11 interpreter for the agents' environment. Leave empty to let uv find or download one.
PYTHON311=""

# Optional shell commands run before every script that needs CUDA or the virtual environments,
# for example to load modules on a cluster: ENV_HOOK="module load cuda/12.8 gcc/12.5"
ENV_HOOK=""

# ---------------------------------------------------------------------------------------------------
# GPUs and model servers (ports are fixed: agents 8000, planner 8001, as test/*/run.sh expects)
# ---------------------------------------------------------------------------------------------------

# Two vLLM servers serve the same model: one answers the main planner, the other every other agent and
# the tools. List the GPU ids of each server, comma-separated. The tensor parallel size of a server is
# the number of GPUs listed. Default: the paper's setup, two GPUs per server (four 80 GB GPUs in total,
# NVLinked in the paper's A100 node), each server with tensor parallel size 2. With fewer GPUs, one GPU
# per server also works (AGENTS_GPUS="0", PLANNER_GPUS="1") but is slower; see README.md.
AGENTS_GPUS="0,1"
PLANNER_GPUS="2,3"

# Context length and the maximum number of concurrent sequences of each server (as in the paper).
MAX_MODEL_LEN=32768
MAX_NUM_SEQS=256

# Fraction of each GPU's memory that vLLM may use (vLLM's default is 0.9).
GPU_MEMORY_UTILIZATION=0.9

# Seconds to wait for each server to load the model before giving up.
SERVER_TIMEOUT=1800
