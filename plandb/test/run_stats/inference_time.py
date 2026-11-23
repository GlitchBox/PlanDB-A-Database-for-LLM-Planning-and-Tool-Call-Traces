"""Inference time per question of every run of verdicts.RUNS (the baseline B and the IR runs), from the
consolidated job log of each run, and the totals and means per configuration.

Where the time comes from. Each run's job log (agentflow_benchmarks_<results folder>.log, which
experiments/run_benchmarks.sh writes in the folder above the run's test/ folder, i.e. baseline/ or
plandb/) holds the output of every question: run.sh prints
"LABEL: <results folder>" and "TASK: <benchmark>" before a benchmark's questions, and test/solve.py
ends each question with
    ## Execution Statistics for Problem <index>:
    ==>Total steps executed: <n>
    ==>Total execution time: <seconds> seconds
The same lines are in the question's own log (test/<benchmark>/logs/<results folder>/<index>.log, which
run.sh writes with tee); the script reads both and stops unless they agree for every question. Only
the job logs in the run's own folder are read, and each question must have exactly one time there (a
run that is resumed skips the questions it finished, and a question that was interrupted printed no
time). In the paper's runs each run was one Slurm job with its own job log.

What the time covers. solve.py starts the clock after the planner's query analysis and stops it after
the final answer is saved: every step (planner, executor and tool, verifier) and the final answer,
but not the query analysis, nor the solver's start-up (loading tools). The output JSON's
execution_time is shorter still (it stops before the final answer), so it is not used. The questions
of a run ran 4 at a time (run.sh: parallel -j 4) against the same model servers, so a question's time
is its latency with three other questions in flight, not the time it would take alone; every run here
used the same setup (4 at a time, the same two servers).

Printed, per configuration, for AIME24, AMC23, GameOf24 and all 370 questions:
  1. the total time (the sum over the questions), averaged over the configuration's runs;
  2. the time per question: the sum over all questions of all the configuration's runs, divided by the
     number of questions and the number of runs (the mean over every question of every run; since every
     run has the same questions, it equals the mean of the runs' per-question means).

Run from plandb/test/ (standard library only):
    python run_stats/inference_time.py <repository folder>
"""

import argparse
import glob
import os
import re
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from verdicts import RUNS, TASKS  # noqa: E402

ALL = "all"
NAMES = {"aime24": "AIME24", "amc23": "AMC23", "gameof24": "GameOf24", ALL: "All"}
TIME_LINE = re.compile(r"==>Total execution time: ([\d.]+) seconds")


def job_log_times(path):
    """{(results folder, benchmark, index): [seconds, ...]} from one job log."""
    times = defaultdict(list)
    label = task = index = None
    with open(path, errors="replace") as f:
        for line in f:
            if line.startswith("LABEL: "):
                label = line[len("LABEL: "):].strip()
            elif line.startswith("TASK: "):
                task = line[len("TASK: "):].strip()
            elif line.startswith("## Execution Statistics for Problem "):
                index = int(line.split()[-1].rstrip(":"))
            elif index is not None:
                m = TIME_LINE.match(line)
                if m:
                    times[(label, task, index)].append(float(m.group(1)))
                    index = None
    return times


def question_log_time(root, test_dir, task, folder, index):
    path = os.path.join(root, test_dir, task, "logs", folder, f"{index}.log")
    with open(path, errors="replace") as f:
        found = TIME_LINE.findall(f.read())
    return float(found[-1]) if found else None


def run_times(root, test_dir, folder):
    """{(benchmark, index): seconds} for every question of a run, from the job logs in the run's own folder,
    checked against the questions' own logs."""
    found = defaultdict(list)
    jobs = sorted(glob.glob(os.path.join(root, os.path.dirname(test_dir), "agentflow_benchmarks_*.log")))
    for path in jobs:
        for key, values in job_log_times(path).items():
            if key[0] == folder:
                found[key[1:]] += values
    times = {}
    for task, n in TASKS.items():
        for i in range(n):
            values = found.get((task, i), [])
            if len(values) != 1:
                raise SystemExit(f"{folder} {task}/{i}: {len(values)} times in the job logs of "
                                 f"{os.path.dirname(test_dir) or '.'}, expected 1")
            own = question_log_time(root, test_dir, task, folder, i)
            if own is None or abs(own - values[0]) > 0.005:
                raise SystemExit(f"{folder} {task}/{i}: the job log says {values[0]} s, the question's log {own}")
            times[(task, i)] = values[0]
    return times


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="the repository folder (holding baseline/ and plandb/)")
    args = parser.parse_args()

    benches = [*TASKS, ALL]
    sizes = {**TASKS, ALL: sum(TASKS.values())}
    totals = defaultdict(list)  # configuration -> [{benchmark: total seconds} per run]
    for config, test_dir, folder in RUNS:
        times = run_times(args.root, test_dir, folder)
        run = {b: sum(t for (task, _), t in times.items() if b in (ALL, task)) for b in benches}
        totals[config].append(run)

    print("### Total inference time, sum over the questions (mean over runs)\n")
    print("| Configuration | Runs | " + " | ".join(f"{NAMES[b]} ({sizes[b]})" for b in benches) + " |")
    print("|---|---|" + "---|" * len(benches))
    for config, runs in totals.items():
        cells = [f"{sum(r[b] for r in runs) / len(runs) / 3600:.2f} h" for b in benches]
        print(f"| {config} | {len(runs)} | " + " | ".join(cells) + " |")

    print("\n### Inference time per question (sum over the runs' questions / (questions x runs))\n")
    print("| Configuration | Runs | " + " | ".join(f"{NAMES[b]} ({sizes[b]})" for b in benches) + " |")
    print("|---|---|" + "---|" * len(benches))
    for config, runs in totals.items():
        cells = [f"{sum(r[b] for r in runs) / (sizes[b] * len(runs)):.1f} s" for b in benches]
        print(f"| {config} | {len(runs)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
