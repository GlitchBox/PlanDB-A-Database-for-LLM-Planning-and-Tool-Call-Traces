# PlanDB-A-Database-for-LLM-Planning-and-Tool-Call-Traces

The codebase contains a prototype of PlanDB for submission at ICDE 2027. The codebase runs experiments using the AgentFlow framework. It also scores trajectories, builds the plan store and facilitates the reuse of saved plans.

This repository is the artifact of the paper. It holds everything needed to reproduce the paper's results section: the code of the 14 experiment runs, the scripts that build the plan stores, the three datasets, and the scripts that report the results: accuracy, input tokens, output tokens, LLM calls, and reused steps vs total steps.

## Contents

- [Overview](#overview)
- [Repository layout](#repository-layout)
- [Requirements](#requirements)
- [Setup](#setup)
- [Analyzing the paper's runs without a GPU](#analyzing-the-papers-runs-without-a-gpu)
- [Running the experiments](#running-the-experiments)
- [Analyzing the results](#analyzing-the-results)
- [Checks that need no GPU](#checks-that-need-no-gpu)
- [Differences from the paper's setup](#differences-from-the-papers-setup)
- [Troubleshooting](#troubleshooting)

## Overview

Every run solves 370 math questions: 30 from AIME 2024, 40 from AMC 2023 and 300 from Game of 24. All agents of AgentFlow (planner, executor, verifier, generator) use Qwen3.8-27B in BF16 with thinking disabled, served locally by two vLLM servers: one answers the main planner, the other every other agent and the tools. Every agent samples with temperature 0 and frequency penalty 0, every reply is limited to 8,192 output tokens, and a question is limited to 10 steps and 720 seconds.

The 14 runs, in the order `experiments/run_all.sh` runs them:

| # | Run | Name in the paper | Code | Plan store | Choice rule | Backtracking |
|---|---|---|---|---|---|---|
| 1 | Baseline | Baseline | `baseline/` (AgentFlow without the IR) | – | – | – |
| 2 | C0 | (store source) | `plandb/` (AgentFlow with the IR) | – (no reuse) | – | – |
| | *build the stores from C0* | | | | | |
| 3, 4 | C_uni, runs 1 and 2 | Uniform | `plandb/` | `store.json` | uniform | no |
| 5, 6 | C_uni_bt, runs 1 and 2 | Uniform + BT | `plandb/` | `store.json` | uniform | yes |
| 7, 8 | C_scheme1, runs 1 and 2 | Scheme 1 | `plandb/` | `store_scored.json` | scheme 1 | no |
| 9, 10 | C_scheme1_bt, runs 1 and 2 | Scheme 1 + BT | `plandb/` | `store_scored.json` | scheme 1 | yes |
| 11, 12 | C_scheme2, runs 1 and 2 | Scheme 2 | `plandb/` | `store_scored.json` | scheme 2 | no |
| 13, 14 | C_scheme2_bt, runs 1 and 2 | Scheme 2 + BT | `plandb/` | `store_scored.json` | scheme 2 | yes |

- **Baseline** runs the original AgentFlow, without the intermediate representation (IR) and without reuse.
- **C0** runs AgentFlow with the IR but without reuse. Its trajectories build the plan store; the paper does not report it as a configuration.
- The **reuse runs** read the store built from C0. A question whose abstract query (IR) matches a stored tree follows the tree: at each node it chooses one of the usable children, uniformly at random (uniform) or by the node scores (scheme 1 pools the trajectories' statistics; scheme 2 weights them by the similarity of their REL/FUNC labels). A step forced from the tree skips the planner's next-step call. With backtracking, a failed forced step (tool error, verifier reply without output values, no requested output bound) or a node without a usable child sends the walk back to the nearest ancestor with an untried usable child. A question may follow any stored path, its own included. The run number seeds the random choices, so the two runs of a configuration can differ; the paper reports their mean.

Dependencies: runs 3 to 14 read a store built from C0 (run 2), and runs 7 to 14 read the scored store. The baseline depends on nothing. The reuse runs do not read one another.

## Repository layout

```
README.md
config.example.sh            configuration template (paths, GPUs); copy to config.sh
api_keys.example.env         API key of the Google search tool; copy to api_keys.env
scripts/
  common.sh                  sourced by every script: reads config.sh and api_keys.env, sets the run labels
setup/
  setup_agentflow_env.sh     environment of the agents (Python 3.11) + the Wikipedia tool's embedding model
  requirements_agentflow.txt packages of that environment (besides torch, transformers and vLLM)
  setup_vllm_env.sh          environment of the model servers (vLLM 0.26.0) + Qwen3.8-27B weights
  setup_analysis_env.sh      environment of the analysis (the Qwen3.8 tokenizer)
serve/
  serve_model.sh             launches one vLLM server (planner or agents) in a tmux session
  start_servers.sh           launches both servers and waits until they answer
  stop_servers.sh            stops both servers
experiments/
  run_all.sh                 the 14 runs, one after another, and the stores in between
  run_benchmarks.sh          one run (AIME24, AMC23, Game of 24) with one code tree and one set of options
  build_stores.sh            the plan stores from C0 (store.json, store_scored.json)
analysis/
  run_analysis.sh            counts the tokens, then runs the five report scripts below
  accuracy.py                accuracy (offline scorer)
  input_tokens.py            input tokens
  output_tokens.py           output tokens (counted + JSON-whitespace estimate)
  llm_calls.py               LLM calls of the steps
  reused_steps.py            reused steps vs total steps
  unpack_paper_runs.sh       unpacks the paper's runs (paper_data/runs/) into paper_runs/
  lib/                       shared code of the report scripts
    report.py                the 14 runs, their configurations, and the per-run / per-configuration tables
    count_tokens.py          counts the input and output tokens of every agent call (writes the token CSVs)
    output_layout_tokens.py  estimates the output tokens lost to JSON whitespace (IR runs)
    count_llm_calls.py       counts the LLM calls and the reused steps of one question
datasets/
  aime24/, amc23/, gameof24/ data.json of each benchmark (30, 40, 300 questions); linked into both code trees
paper_data/
  runs/                      raw outputs of the paper's 14 runs, one .tar.xz per run, named after the run
                             (baseline, C0, C_uni-run1, ..., C-scheme2-bt-run2; 13 MB in all)
  tokens/                    token counts of the paper's runs, counted on the cluster (two CSVs)
  stores/                    the plan stores built from the paper's C0 (store.json, store_scored.json)
plandb/                      AgentFlow with the IR, the plan store and plan reuse
  agentflow/agentflow/       the agent framework (planner, executor, verifier, memory, tools, LLM engine)
    models/ir/               IR: schema, validation, canonicalization, runtime, prompts;
                             reuse.py: plan store (build_store, score_store), tree walk, choice rules, backtracking
  test/solve.py              solves one question (the step loop)
  test/<benchmark>/run.sh    solves every question of a benchmark (4 at a time) for one run
  test/<benchmark>/data      link to datasets/<benchmark>
  test/benchmark_options.sh  options shared by run.sh and the experiment scripts
  test/tree_reuse/           build_store.py (plan stores), score_store.py (offline node scoring)
  test/run_stats/            offline_score.py (the offline scorer), runs.py (reads a run's outputs and logs)
  tests/                     unit tests of the IR and the plan store
  LICENSE                    AgentFlow's MIT license
baseline/                    the original AgentFlow (no IR), with the same model, tools and limits
  agentflow/agentflow/       the agent framework
  test/                      solve.py, benchmark_options.sh, <benchmark>/run.sh, <benchmark>/data
  LICENSE                    AgentFlow's MIT license
```

<!-- Created by the scripts (and ignored by git): `config.sh`, `api_keys.env`, `envs/` and `hf_cache/` (default locations of the environments and the model cache), `logs/` (server logs), the runs' outputs in `<tree>/test/<benchmark>/{results,logs}/` with job logs `<tree>/agentflow_benchmarks_<folder>.log`, the stores in `plandb/test/tree_reuse/<C0 folder>/`, `paper_runs/` (the unpacked paper runs), and the report files in `analysis/output/` and `analysis/output_paper/`.

Both code trees keep AgentFlow's layout (`agentflow/agentflow/...`, `test/...`). Only the parts the experiments use are included: the training framework of AgentFlow, the other benchmarks, and the LLM engines of other providers are left out. -->

## Requirements

**Hardware.** A Linux machine with four NVIDIA GPUs with 80 GB of memory each (A100 80 GB or H100), preferably connected by NVLink, as in the paper. Each of the two servers holds a full copy of the model (about 56 GB of weights) on two GPUs with tensor parallelism: GPUs 0 and 1 serve the agents, GPUs 2 and 3 the planner (`AGENTS_GPUS="0,1"`, `PLANNER_GPUS="2,3"` in `config.sh`). With only two GPUs, one per server works too (`AGENTS_GPUS="0"`, `PLANNER_GPUS="1"`) but is slower. About 80 GB of free disk for the weights and the three environments, and 8 or more CPU cores.

**Software.**
- An NVIDIA driver that supports the CUDA version of vLLM 0.26.0's PyTorch build (printed at the end of `setup/setup_vllm_env.sh`; check the driver with `nvidia-smi`). The paper's runs used CUDA 12.8.1.
- [uv](https://docs.astral.sh/uv/) (the setup installs it with `pip --user` if it is missing; uv also downloads Python 3.11 if needed).
- `tmux` (the servers run in tmux sessions), GNU `parallel` (each benchmark solves four questions at a time), `curl`, and `python3` for the first uv install.
- Internet access during setup (packages, model weights) and, during the runs, for the two search tools (Wikipedia, and Google search if its key is set).

**API key (optional).** Only the Google search tool needs a key: it calls Gemini with Google Search grounding (`GOOGLE_API_KEY`, a Gemini API key). In the paper's runs it was available. Without the key it is left out of the toolbox, which can change a few trajectories. The other three tools need no key: the generalist and Python tools run on the local servers, and the Wikipedia search tool picks pages with the local model and ranks their passages with a local embedding model (`sentence-transformers/all-mpnet-base-v2`, downloaded during setup).

<!-- **Time.** With two A100 GPUs per server each of the paper's runs took 3.9 to 5.7 hours, about 61 hours for all 14 runs. Expect longer runs with one GPU per server. -->

The repository's path must not contain spaces.

## Setup

### 1. Configure paths and GPUs

```bash
cp config.example.sh config.sh
```

Edit `config.sh`:

| Variable | Meaning | Default |
|---|---|---|
| `AGENTFLOW_VENV` | environment of the agents (Python 3.11) | `$REPO_ROOT/envs/agentflow` |
| `VLLM_VENV` | environment of the model servers (vLLM 0.26.0) | `$REPO_ROOT/envs/vllm` |
| `ANALYSIS_VENV` | environment of the analysis (tokenizer) | `$REPO_ROOT/envs/analysis` |
| `HF_HOME` | Hugging Face cache for the weights (about 56 GB) and the tokenizer | `$REPO_ROOT/hf_cache` |
| `PYTHON311` | a Python 3.11 interpreter; empty lets uv find or download one | empty |
| `ENV_HOOK` | shell commands run first, e.g. `module load cuda/12.8` on a cluster | empty |
| `AGENTS_GPUS`, `PLANNER_GPUS` | GPU ids of each server; the tensor parallel size is the number of ids | `0,1` and `2,3` (paper) |
| `MAX_MODEL_LEN`, `MAX_NUM_SEQS` | context length and concurrent sequences of each server | 32768, 256 |
| `GPU_MEMORY_UTILIZATION` | share of GPU memory vLLM may use | 0.9 |
| `SERVER_TIMEOUT` | seconds to wait for a server to load the model | 1800 |

Paths must be absolute (they may use `$REPO_ROOT` or `$HOME`). The ports are fixed: 8000 for the agents and 8001 for the planner.

### 2. API key of the Google search tool (optional)

```bash
cp api_keys.example.env api_keys.env
```

Fill in `GOOGLE_API_KEY` (a Gemini API key). Every script exports it. `api_keys.env` is ignored by git.

### 3. Build the environments and download the model

```bash
bash setup/setup_agentflow_env.sh
```

```bash
bash setup/setup_vllm_env.sh
```

```bash
bash setup/setup_analysis_env.sh
```

- `setup_agentflow_env.sh` builds the agents' environment: AgentFlow's dependencies with the versions of the paper's runs (openai 1.75.0, torch 2.7.0 for CUDA 12.8, transformers 4.53.3, vllm 0.9.2, ...), and downloads the Wikipedia tool's local embedding model (`sentence-transformers/all-mpnet-base-v2`) to `HF_HOME`. Both code trees run from this one environment; nothing is installed in editable mode (`PYTHONPATH` selects the tree). At the end it checks that both trees import.
- `setup_vllm_env.sh` builds the serving environment with vLLM 0.26.0 and downloads `Qwen/Qwen3.8-27B` to `HF_HOME`. It is separate because the agents' environment pins vLLM 0.9.2, which cannot load Qwen3.8; the agents reach the servers over HTTP.
- `setup_analysis_env.sh` builds the analysis environment (transformers, tokenizers, jinja2) and loads the Qwen3.8 tokenizer. The analysis can run on another machine than the experiments.

None of the setup steps needs a GPU.

### 4. Start the model servers (smoke test)

```bash
bash serve/start_servers.sh
```

The script launches both servers in tmux sessions (`plandb_vllm_planner`, `plandb_vllm_agents`), waits until each answers, and checks the served model names. Server output goes to `logs/vllm_8000.log` and `logs/vllm_8001.log`. `experiments/run_all.sh` starts the servers itself (it reuses running ones), so this step only checks the setup. Stop them with:

```bash
bash serve/stop_servers.sh
```

## Analyzing the paper's runs without a GPU

`paper_data/runs/` holds the raw outputs of the paper's 14 runs, one archive per run, named after the run:

| Archive | Run | Results folder inside |
|---|---|---|
| `baseline.tar.xz` | Baseline | `baseline_local_qwen38_t0_fp0_mt8192` |
| `C0.tar.xz` | C0 | `ir_reuse_local_qwen38_t0_fp0_mt8192` |
| `C_uni-run1.tar.xz`, `C_uni-run2.tar.xz` | C_uni (Uniform) | `..._all-run1`, `..._all-run2` |
| `C_uni-bt-run1.tar.xz`, `C_uni-bt-run2.tar.xz` | C_uni_bt (Uniform + BT) | `..._all-bt-run1`, `..._all-bt-run2` |
| `C-scheme1-run1.tar.xz`, `C-scheme1-run2.tar.xz` | C_scheme1 (Scheme 1) | `..._all-scheme1-run1`, `..._all-scheme1-run2` |
| `C-scheme1-bt-run1.tar.xz`, `C-scheme1-bt-run2.tar.xz` | C_scheme1_bt (Scheme 1 + BT) | `..._all-scheme1-bt-run1`, `..._all-scheme1-bt-run2` |
| `C-scheme2-run1.tar.xz`, `C-scheme2-run2.tar.xz` | C_scheme2 (Scheme 2) | `..._all-scheme2-run1`, `..._all-scheme2-run2` |
| `C-scheme2-bt-run1.tar.xz`, `C-scheme2-bt-run2.tar.xz` | C_scheme2_bt (Scheme 2 + BT) | `..._all-scheme2-bt-run1`, `..._all-scheme2-bt-run2` |

Each archive holds every question's output JSON and log, and the run's job log (one Slurm job per run); `...` stands for `ir_reuse_local_qwen38_t0_fp0_mt8192`. The analysis can run on them on any machine with Python 3.11 and uv, without the model, the agents' environment or a GPU:

```bash
cp config.example.sh config.sh
```

```bash
bash setup/setup_analysis_env.sh
```

```bash
bash analysis/run_analysis.sh --paper-runs
```

The last command unpacks the archives into `paper_runs/`, counts the tokens of every agent call with the Qwen3.8-27B tokenizer, and writes the tables to `analysis/output_paper/` (see [Analyzing the results](#analyzing-the-results) for the files). It takes a few minutes. Add `--paper-tokens` to take the tokens from the CSVs counted on the cluster (`paper_data/tokens/`) instead of counting them again; the counts are identical.

The results are the paper's: the accuracy table below, and the token, LLM-call and reused-step numbers of the paper's cost section. Some metadata fields and log lines in the archives show the cluster's paths; the analysis does not read them. `paper_runs/` has the repository's layout (`baseline/test/<benchmark>/{results,logs}/<folder>/`, `plandb/test/...`), so the store builder can also be pointed at it.

## Running the experiments

### All 14 runs

```bash
bash experiments/run_all.sh
```

The script starts the servers, runs the 14 runs in the order of the table above, builds the plan stores after C0, and stops the servers at the end. Run it inside `tmux` or `screen`, or with `nohup`, since it takes days:

```bash
nohup bash experiments/run_all.sh > run_all.log 2>&1 &
```

Options:

| Option | Effect |
|---|---|
| `--from <n>`, `--to <n>` | run only runs n to m of the table (1 to 14); the stores are built before run 3 if they are missing |
| `--paper-store` | do not build the stores from the local C0; copy the stores built from the paper's C0 (`paper_data/stores/`), so the reuse runs walk exactly the paper's trees |
| `--keep-servers` | leave the servers running at the end |

**Resuming.** Run the same command again. A finished run is skipped, and an unfinished run continues with the questions that have no output yet (`run.sh` skips every question that has an output file). If a run ends with missing outputs (for example after a server crash), the script stops and says so; rerun it.

**Using the paper's store.** The reuse runs depend on the trees that C0 produced. A new C0 run differs from the paper's in some trajectories, so its trees differ too. To isolate the reuse runs from that variation, use `--paper-store`. Building the store from the paper's C0 outputs with `experiments/build_stores.sh` gives the same trees as `paper_data/stores/` (checked when preparing this artifact).

### One run

`experiments/run_benchmarks.sh` runs one run (all three benchmarks) against running servers:

```bash
bash serve/start_servers.sh
```

```bash
bash experiments/run_benchmarks.sh baseline baseline_local_qwen38 baseline_local_qwen38_t0_fp0_mt8192 --planner-temperature 0 --planner-frequency-penalty 0 --max-tokens 8192
```

```bash
bash experiments/run_benchmarks.sh plandb ir_reuse_local_qwen38 ir_reuse_local_qwen38_t0_fp0_mt8192_all-scheme1-bt-run1 --planner-temperature 0 --planner-frequency-penalty 0 --max-tokens 8192 --tree-store plandb/test/tree_reuse/ir_reuse_local_qwen38_t0_fp0_mt8192/store_scored.json --reuse-experiment all --reuse-run 1 --reuse-choice scheme1 --reuse-backtrack yes
```

The arguments are the code tree, the label, the results folder that `run.sh` will write (it names the job log and is checked at the end), and the options of `<tree>/test/benchmark_options.sh`. `run.sh` appends `_t0_fp0_mt8192` to the label and, for a reuse run, `_<experiment>[-<choice>][-bt]-run<n>`.

### Plan stores

```bash
bash experiments/build_stores.sh
```

builds the stores of the reuse runs from C0, in `plandb/test/tree_reuse/ir_reuse_local_qwen38_t0_fp0_mt8192/` (`run_all.sh` calls it after C0):

| File | Content | Built by | Used by |
|---|---|---|---|
| `store.json` | merged abstraction trees: one tree per abstract-query fingerprint; identical steps merge into one node that lists the questions that took it; no concrete values | `tree_reuse/build_store.py` | Uniform, Uniform + BT |
| `store_scored.json` | `store.json` plus per-node totals for each REL/FUNC label key: visits N, resolution R, final-answer correctness E (offline scorer) | `tree_reuse/score_store.py` | Scheme 1, Scheme 2 (+ BT) |

Correctness in the stores comes from the offline scorer (`test/run_stats/offline_score.py`), which needs no LLM. The tree walk never reads correctness; only the node scores of `store_scored.json` use it. `build_stores.sh --paper` copies the paper's stores instead.

### Outputs of a run

For run folder `<folder>` and benchmark `<b>` in code tree `<tree>` (`plandb` or `baseline`):

- `<tree>/test/<b>/results/<folder>/output_<i>.json`: question `i`'s trajectory: query analysis, IR (abstract query, abstraction tree), every step's prompts and replies, the reuse record (`tree_reuse`: forced steps, choices, scores, backtracks), memory, final answer (`direct_output`), step count and time;
- `<tree>/test/<b>/logs/<folder>/<i>.log`: question `i`'s log, including the time statistics;
- `<tree>/agentflow_benchmarks_<folder>.log`: the job log of the whole run.

## Analyzing the results

After all 14 runs are complete:

```bash
bash analysis/run_analysis.sh
```

The analysis needs no GPU and no server. Each measure has its own script and its own file in `analysis/output/`. Every file holds two tables:
1. **per run**: one row for each of the 14 runs;
2. **per configuration**: the mean of the two runs of each reuse configuration (Baseline and C0 have one run each).

Both have one column per benchmark (AIME24, AMC23, Game of 24) and one for all 370 questions.

| Script | Output | Measure | Each cell |
|---|---|---|---|
| `analysis/accuracy.py` | `accuracy.md` | accuracy | correct answers (accuracy %) |
| `analysis/input_tokens.py` | `input_tokens.md` | input tokens of all agent calls | total over the questions |
| `analysis/output_tokens.py` | `output_tokens.md` | output tokens of all agent calls | total over the questions (counted + JSON-whitespace estimate; a third table gives the estimate) |
| `analysis/llm_calls.py` | `llm_calls.md` | LLM calls of the steps | total over the questions |
| `analysis/reused_steps.py` | `reused_steps.md` | reused steps vs total steps | reused / total (reused %) |

`run_analysis.sh` first counts the tokens of every agent call (`analysis/lib/count_tokens.py`, into `analysis/output/tokens/*.csv`), which the two token scripts read. `accuracy.py` also writes every question's verdict, with the scorer's reasoning, to `analysis/output/verdicts/<run>.json`.

How each measure is computed:

- **Accuracy**: a model-free scorer (`plandb/test/run_stats/offline_score.py`, applied by `analysis/accuracy.py`). A Game of 24 answer counts if its expression uses each of the four numbers once with `+ - * /` and parentheses and equals 24 exactly. An AIME or AMC answer counts if its final integer equals the reference.
- **Input tokens**: counted offline with the Qwen3.8-27B tokenizer and chat template over the saved prompts of every agent call (query analysis, next step, executor, verifier, final answer); tool-internal calls are not counted. Prompts are saved as sent, so the counts are exact.
- **Output tokens**: the replies of the same calls, counted the same way. The IR runs save structured replies after parsing, which drops the JSON whitespace the model wrote. `analysis/lib/output_layout_tokens.py` estimates it by counting each such reply with the JSON indented and with the top-level keys unindented, the two layouts the model used, weighted by how often each layout appears among the replies saved as written. The baseline's replies are saved as written and need no estimate.
- **LLM calls**: the calls of the steps, i.e. the planner's next-step calls (a forced step makes none), the executor and the verifier. Query analysis and final answer add one call each to every question in every configuration and are left out.
- **Reused steps**: steps forced from a stored tree (the planner made no next-step call), out of all steps; checked against each output's reuse record.

Each script can also be run alone with the folder that holds `baseline/` and `plandb/` as its argument, for example `python analysis/reused_steps.py .` or `python analysis/accuracy.py paper_runs`; see each script's docstring.

<!-- ### The paper's numbers

The paper's accuracy table (mean over runs; Baseline one run, every other configuration two runs):

| Configuration | AIME24 (30) | AMC23 (40) | Game of 24 (300) | All (370) |
|---|---|---|---|---|
| Baseline | 80.0 | 100.0 | 98.0 | 96.8 |
| Uniform | 80.0 | 97.5 | 97.7 | 96.2 |
| Uniform + BT | 90.0 | 96.3 | 97.8 | 97.0 |
| Scheme 1 | 78.3 | 98.8 | 98.7 | 97.0 |
| Scheme 1 + BT | 85.0 | 93.8 | 99.3 | 97.6 |
| Scheme 2 | 85.0 | 97.5 | 97.5 | 96.5 |
| Scheme 2 + BT | 81.7 | 96.3 | 99.5 | 97.7 |

Over all 370 questions, the paper reports that the six reuse configurations reduce the input tokens by 19.6% to 29.2%, the output tokens by 13.5% to 29.7% and the LLM calls by 7.6% to 19.7% relative to Baseline, and that 80.6% to 86.0% of their steps were reused. Run-to-run variation is large on AIME24 and AMC23 (one question is 3.3 and 2.5 points), so a reproduction is expected to show the same trends, not the same digits. The two runs of Scheme 1 in the paper answered 362 and 356 questions correctly.

`paper_data/tokens/` holds the token counts of the paper's runs, counted on the cluster with `count_tokens.py` (the IR CSV also has columns for earlier runs not reported in the paper). `run_analysis.sh --paper-runs` (see [Analyzing the paper's runs without a GPU](#analyzing-the-papers-runs-without-a-gpu)) counts the same tokens from the raw outputs in `paper_data/runs/` and reproduces these CSVs exactly, the accuracy table above, and the token, LLM-call and reused-step numbers above. -->

<!-- ## Checks that need no GPU

Unit tests of the IR and the plan store (agents' environment):

```bash
cd plandb && PYTHONPATH=$PWD "$AGENTFLOW_VENV/bin/python" -m pytest -q tests
```

(All pass when preparing this artifact; one or two tests are skipped when an optional package, such as the `openai` client's schema parser, is missing. Replace `$AGENTFLOW_VENV` with the path from `config.sh`.)

The stores of the paper can be inspected directly in `paper_data/stores/` (`store.json`: 36 trees, 97 nodes, 345 eligible questions). -->

## Differences from the paper's setup

- **Job scheduler.** Each of the paper's runs was one Slurm job on a cluster node; here the runs execute one after another on the local machine (`run_all.sh`), with the same per-run steps.
- **Training framework.** AgentFlow's training code (trainer, server, verl integration) and its other benchmarks are not included.

## Troubleshooting

- **A server does not start.** Read `logs/vllm_8000.log` or `logs/vllm_8001.log`, or attach to the session (`tmux attach -t plandb_vllm_agents`). Out-of-memory errors at start-up: lower `MAX_NUM_SEQS` or `MAX_MODEL_LEN`, or check that each server has two GPUs.<!-- - Qwen3.8 is a hybrid model, and each running sequence holds one Mamba state block, which is why `MAX_NUM_SEQS` is 256 rather than vLLM's default of 1024. -->
- **"No server serves ... on port ..."**: another process uses port 8000 or 8001, or the servers are not running (`bash serve/start_servers.sh`).
- **A run stops with missing outputs.** Look at the question logs in `<tree>/test/<b>/logs/<folder>/`, then rerun `run_all.sh`; it continues where it stopped.
- **The analysis stops with "expected 30/40/300" outputs.** A run is incomplete; finish it first (rerun `run_all.sh`).
- **Weights in the wrong place.** Every script exports `HF_HOME` from `config.sh`; a manual `vllm serve` without it downloads the weights to `~/.cache/huggingface`.

<!-- ## License

AgentFlow is released under the MIT license (`plandb/LICENSE`, `baseline/LICENSE`); the code in this repository builds on it. -->
