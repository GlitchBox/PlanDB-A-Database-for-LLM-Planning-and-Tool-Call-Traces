"""Helpers for reading runs: the output JSONs and question logs of a results folder, and the runs of a
label (the results folders named <label> or <label>_<suffix>, for example <label>_all-run1, under
test/<benchmark>/results/). Used by the plan store scripts (tree_reuse/) and by analysis/; the token CSV
of analysis/lib/count_tokens.py has one column per run of a label, the bare label first.
"""

import csv
import json
import os
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALL = "all"


def find_runs(label: str, test_dir: str, benchmarks: Optional[Sequence[str]] = None) -> Tuple[List[str], List[str]]:
    """(runs, benchmarks): the run folder names of a label, and the benchmarks that have any of them."""
    runs, found = set(), []
    for task in sorted(os.listdir(test_dir)):
        results = os.path.join(test_dir, task, "results")
        if (benchmarks and task not in benchmarks) or not os.path.isdir(results):
            continue
        names = [d for d in os.listdir(results)
                 if (d == label or d.startswith(label + "_")) and os.path.isdir(os.path.join(results, d))]
        if names:
            found.append(task)
            runs.update(names)
    return sorted(runs, key=lambda name: (name != label, name)), found


def outputs(test_dir: str, task: str, run: str) -> Iterator[Tuple[int, Dict]]:
    """(index, output JSON) for every readable output_<index>.json of a run, in index order."""
    folder = os.path.join(test_dir, task, "results", run)
    if not os.path.isdir(folder):
        return
    indices = sorted(int(f[len("output_"):-len(".json")]) for f in os.listdir(folder)
                     if f.startswith("output_") and f.endswith(".json") and f[len("output_"):-len(".json")].isdigit())
    for index in indices:
        try:
            with open(os.path.join(folder, f"output_{index}.json")) as f:
                yield index, json.load(f)
        except (OSError, json.JSONDecodeError):
            continue


def question_log(test_dir: str, task: str, run: str, index: int) -> Optional[str]:
    path = os.path.join(test_dir, task, "logs", run, f"{index}.log")
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return None


def write_csv(path: str, key_columns: Sequence[str], rows: List[Tuple[Tuple, Dict[str, object]]], runs: Sequence[str]) -> None:
    """rows: (key values, {run: value}); a run with no value for a row gets an empty cell."""
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(list(key_columns) + list(runs))
        for keys, values in rows:
            writer.writerow(list(keys) + [_cell(values.get(run)) for run in runs])


def _cell(value):
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.3f}"
    return value
