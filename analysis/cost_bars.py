"""Bar charts of the cost of each configuration (the paper's cost figure): total input tokens, output
tokens, LLM calls and inference time per benchmark (AIME24, AMC23, Game of 24), one panel per benchmark
and measure. The bars are the six reuse configurations; a broken red line marks the baseline. The same
values are printed as markdown tables, with the change relative to the baseline, per benchmark and over
all 370 questions.

Builds on the run statistics scripts in plandb/test/run_stats (standard library) and their data:
  - runs: verdicts.RUNS: the baseline and the six reuse configurations (C0 is not plotted);
  - LLM calls: calls_tables.count_runs (planner next step + verifier + executor, from the output JSONs);
  - tokens: the count_tokens.py CSVs (calls_tables.TOKEN_CSVS, or --token-csvs), row "all calls" (every
    agent call: query analysis, next step, executor, verifier, final answer; tool-internal calls not
    counted). The output tokens add the tokens that the one-line count misses because the model writes its
    JSON indented or with the top level unindented (output_layout_tokens.py's best estimate, per run and
    benchmark, from the JSON that layout_extra_tokens.py writes; 0 for the baseline);
  - time: inference_time.run_times (from the job logs, checked against each question's own log).
Each value is the total over the benchmark's questions, averaged over the configuration's runs.

Run with the analysis environment (matplotlib):
    python analysis/cost_bars.py <repository folder> --layout-extra <layout_extra_tokens.json> --out <figure.pdf> [<figure.png>]
        [--token-csvs <tokens.csv> ...]
"""

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

RUN_STATS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plandb", "test", "run_stats")
sys.path.insert(0, RUN_STATS)
from calls_tables import TOKEN_CSVS, count_runs, read_token_csv  # noqa: E402
from inference_time import run_times  # noqa: E402
from verdicts import RUNS, TASKS  # noqa: E402

BASELINE = "B"
CONFIGS = [  # (verdicts configuration, name in the paper, colour, backtracking)
    ("C_uni", "Uniform", "#2a78d6", False),
    ("C_uni_bt", "Uniform + BT", "#2a78d6", True),
    ("C_scheme1", "Scheme 1", "#eb6834", False),
    ("C_scheme1_bt", "Scheme 1 + BT", "#eb6834", True),
    ("C_scheme2", "Scheme 2", "#1baf7a", False),
    ("C_scheme2_bt", "Scheme 2 + BT", "#1baf7a", True),
]
BENCHMARKS = [("aime24", "AIME24"), ("amc23", "AMC23"), ("gameof24", "Game of 24")]
ALL = "all"
RED = "#d62728"


def load(root, token_csvs, extra_json):
    """(runs, metrics): runs = configuration -> [results folder]; metrics = [(title, value(folder, benchmark))]."""
    runs = {}
    for config, test_dir, folder in RUNS:
        runs.setdefault(config, []).append((test_dir, folder))
    wanted = [BASELINE] + [c for c, *_ in CONFIGS]
    calls = count_runs(root)
    tokens = {}
    for rel in token_csvs:
        tokens.update(read_token_csv(os.path.join(root, rel)))
    with open(extra_json) as f:
        layout_extra = json.load(f)  # {run folder: {benchmark: extra output tokens}}; no entry for the baseline
    times = {f: run_times(root, d, f) for c in wanted for d, f in runs[c]}

    def seconds(f, b):
        return sum(t for (task, _), t in times[f].items() if b in (ALL, task))

    metrics = [  # (title, value of one run on one benchmark)
        ("Input tokens (millions)", lambda f, b: tokens[(f, b, "all calls", "input", "total tokens")] / 1e6),
        ("Output tokens (millions)", lambda f, b: (tokens[(f, b, "all calls", "output", "total tokens")]
                                                   + layout_extra.get(f, {}).get(b, 0)) / 1e6),
        ("LLM calls", lambda f, b: sum(c for c, _ in calls[f][b])),
        ("Inference time (hours)", lambda f, b: seconds(f, b) / 3600),
    ]
    return {c: [f for _, f in runs[c]] for c in wanted}, metrics


def total(runs, config, value, benchmark):
    """value summed over the benchmark's questions, averaged over the configuration's runs."""
    folders = runs[config]
    return sum(value(f, benchmark) for f in folders) / len(folders)


def print_tables(runs, metrics):
    names = {**{b: f"{n} ({TASKS[b]})" for b, n in BENCHMARKS}, ALL: f"All ({sum(TASKS.values())})"}
    for title, value in metrics:
        print(f"\n### {title}, total over the questions (mean over runs); change vs. Baseline\n")
        print("| Configuration | Runs | " + " | ".join(names[b] for b in [*TASKS, ALL]) + " |")
        print("|---|---|" + "---|" * (len(TASKS) + 1))
        base = {b: total(runs, BASELINE, value, b) for b in [*TASKS, ALL]}
        print(f"| Baseline | {len(runs[BASELINE])} | " + " | ".join(f"{base[b]:,.3f}" for b in [*TASKS, ALL]) + " |")
        for config, name, _, _ in CONFIGS:
            cells = []
            for b in [*TASKS, ALL]:
                v = total(runs, config, value, b)
                cells.append(f"{v:,.3f} ({100 * (v - base[b]) / base[b]:+.1f}%)" if base[b] else f"{v:,.3f}")
            print(f"| {name} | {len(runs[config])} | " + " | ".join(cells) + " |")


def plot(runs, metrics, outs):
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 7.5, "hatch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(len(BENCHMARKS), len(metrics), figsize=(7.16, 4.3))
    for row, (b, bname) in enumerate(BENCHMARKS):
        for col, (title, value) in enumerate(metrics):
            ax = axes[row][col]
            base = total(runs, BASELINE, value, b)
            heights = [total(runs, c, value, b) for c, *_ in CONFIGS]
            for k, ((config, name, color, bt), h) in enumerate(zip(CONFIGS, heights)):
                ax.bar(k, h, 0.75, color=color + ("80" if bt else ""), edgecolor=color, linewidth=0.5,
                       hatch="////" if bt else None)
            ax.axhline(base, color=RED, linestyle=(0, (4, 2)), linewidth=1.0, zorder=3)
            ax.set_ylim(0, 1.12 * max(heights + [base]))
            ax.set_xticks([])
            ax.grid(axis="y", color="#e1e0d9", linewidth=0.5)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(length=2, pad=1.5)
            if row == 0:
                ax.set_title(title, fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{bname} ({TASKS[b]})", fontsize=8)
    handles = [Line2D([], [], color=RED, linestyle=(0, (4, 2)), linewidth=1.0, label="Baseline")]
    handles += [Patch(facecolor=color + ("80" if bt else ""), edgecolor=color, linewidth=0.5,
                      hatch="////" if bt else None, label=name) for _, name, color, bt in CONFIGS]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False, fontsize=7.5,
               handlelength=1.8, columnspacing=1.2, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=0.8, w_pad=1.2)
    for out in outs:
        os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
        fig.savefig(out)
        print("\nwrote", out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="the repository folder (holding baseline/ and plandb/)")
    parser.add_argument("--layout-extra", required=True, help="JSON written by layout_extra_tokens.py")
    parser.add_argument("--out", required=True, nargs="+", help="figure file(s) (.pdf, .png or .svg)")
    parser.add_argument("--token-csvs", nargs="+", default=None,
                        help="count_tokens.py CSVs of the runs (absolute, or relative to root; default: calls_tables.TOKEN_CSVS)")
    args = parser.parse_args()
    runs, metrics = load(args.root, args.token_csvs or TOKEN_CSVS, args.layout_extra)
    print_tables(runs, metrics)
    plot(runs, metrics, args.out)


if __name__ == "__main__":
    main()
