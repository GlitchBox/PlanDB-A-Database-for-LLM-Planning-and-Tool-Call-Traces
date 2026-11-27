"""The 14 runs and the table layout shared by the report scripts in analysis/.

RUNS lists every run as (configuration, test dir under the root, results folder): the root is the folder
that holds baseline/ and plandb/ with the runs' results (the repository for local runs, paper_runs/ for
the paper's runs). print_tables prints two markdown tables for one measure:
  1. per run: one row for each of the 14 runs;
  2. per configuration: the mean over the configuration's runs (two runs for every reuse configuration,
     one for Baseline and C0);
with one column per benchmark (AIME24, AMC23, Game of 24) and one for all 370 questions.
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RUN_STATS = os.path.join(REPO, "plandb", "test", "run_stats")  # offline_score.py, runs.py
sys.path.insert(0, RUN_STATS)

from runs import outputs  # noqa: E402

LABEL = "ir_reuse_local_qwen38_t0_fp0_mt8192"
BASELINE = "baseline/test"  # under the root
PLANDB = "plandb/test"
RUNS = [  # (configuration, test dir under the root, results folder)
    ("Baseline", BASELINE, "baseline_local_qwen38_t0_fp0_mt8192"),
    ("C0", PLANDB, LABEL),
    ("C_uni", PLANDB, LABEL + "_all-run1"),
    ("C_uni", PLANDB, LABEL + "_all-run2"),
    ("C_uni_bt", PLANDB, LABEL + "_all-bt-run1"),
    ("C_uni_bt", PLANDB, LABEL + "_all-bt-run2"),
    ("C_scheme1", PLANDB, LABEL + "_all-scheme1-run1"),
    ("C_scheme1", PLANDB, LABEL + "_all-scheme1-run2"),
    ("C_scheme1_bt", PLANDB, LABEL + "_all-scheme1-bt-run1"),
    ("C_scheme1_bt", PLANDB, LABEL + "_all-scheme1-bt-run2"),
    ("C_scheme2", PLANDB, LABEL + "_all-scheme2-run1"),
    ("C_scheme2", PLANDB, LABEL + "_all-scheme2-run2"),
    ("C_scheme2_bt", PLANDB, LABEL + "_all-scheme2-bt-run1"),
    ("C_scheme2_bt", PLANDB, LABEL + "_all-scheme2-bt-run2"),
]
PAPER_NAMES = {"Baseline": "Baseline", "C0": "C0 (store source)", "C_uni": "Uniform", "C_uni_bt": "Uniform + BT",
               "C_scheme1": "Scheme 1", "C_scheme1_bt": "Scheme 1 + BT", "C_scheme2": "Scheme 2",
               "C_scheme2_bt": "Scheme 2 + BT"}
TASKS = {"aime24": 30, "amc23": 40, "gameof24": 300}
ALL = "all"
BENCHMARKS = [*TASKS, ALL]
COLUMNS = {"aime24": "AIME24 (30)", "amc23": "AMC23 (40)", "gameof24": "Game of 24 (300)", ALL: "All (370)"}
QUESTIONS = {**TASKS, ALL: sum(TASKS.values())}


def run_name(config, folder):
    """'C_uni run 1' for a reuse run, the configuration's name for a single run."""
    if "-run" in folder:
        return f"{config} run {folder.rsplit('-run', 1)[1]}"
    return config


def configurations():
    """{configuration: [results folder, ...]} in the order of RUNS."""
    configs = {}
    for config, _, folder in RUNS:
        configs.setdefault(config, []).append(folder)
    return configs


def run_outputs(root, test_dir, folder, task):
    """[(index, output JSON)] of one run and benchmark; stops unless every question has an output."""
    got = list(outputs(os.path.join(root, test_dir), task, folder))
    if len(got) != TASKS[task]:
        raise SystemExit(f"{folder}/{task}: {len(got)} outputs in {os.path.join(root, test_dir)}, expected {TASKS[task]}")
    return got


def mean(values):
    """Mean of numbers, or element-wise mean of tuples of numbers."""
    if isinstance(values[0], tuple):
        return tuple(sum(v[i] for v in values) / len(values) for i in range(len(values[0])))
    return sum(values) / len(values)


def print_tables(title, values, cell, note=None):
    """Print the per-run and per-configuration tables of one measure.

    values: {results folder: {benchmark or ALL: value}}, a number or a tuple of numbers;
    cell(value, benchmark) -> the printed cell (it gets the mean over the runs in the second table)."""
    header = " | ".join(COLUMNS[b] for b in BENCHMARKS)
    rule = "|---" * (len(BENCHMARKS) + 1) + "|"
    print(f"### {title}, per run\n")
    if note:
        print(note + "\n")
    print(f"| Run | {header} |\n{rule}")
    for config, _, folder in RUNS:
        print(f"| {run_name(config, folder)} | " + " | ".join(cell(values[folder][b], b) for b in BENCHMARKS) + " |")
    print(f"\n### {title}, mean of the runs of each configuration\n")
    print(f"| Configuration | Name in the paper | Runs | {header} |\n|---|---{rule}")
    for config, folders in configurations().items():
        cells = [cell(mean([values[f][b] for f in folders]), b) for b in BENCHMARKS]
        print(f"| {config} | {PAPER_NAMES[config]} | {len(folders)} | " + " | ".join(cells) + " |")
    print()


def number(x):
    """1,234 for whole numbers, 1,234.5 otherwise (means of two runs)."""
    return f"{x:,.0f}" if float(x).is_integer() else f"{x:,.1f}"


def read_token_csvs(paths):
    """{(results folder, benchmark, calls, tokens, statistic): value} from the CSVs that lib/count_tokens.py
    writes (one column per run; rows benchmark, calls, tokens, statistic), for example
    (folder, "aime24", "all calls", "input", "total tokens")."""
    import csv
    values = {}
    for path in paths:
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        for row in rows[1:]:
            for folder, x in zip(rows[0][4:], row[4:]):
                try:
                    values[(folder, *row[:4])] = float(x)
                except ValueError:
                    pass
    return values


def percent(part, whole):
    """part / whole as a percentage with one decimal, rounded half up (96.25 -> 96.3), as in the paper."""
    from decimal import ROUND_HALF_UP, Decimal
    return str((Decimal(repr(100 * part / whole)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)))
