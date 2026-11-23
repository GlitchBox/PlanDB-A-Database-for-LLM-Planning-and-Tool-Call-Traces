"""Extend the merged store with the totals the node scoring experiment chooses by, and fix its
comparison set.

The store (store.json, built by build_store.py from C0, without bindings) is read and not changed.
For every eligible question, its C0 output gives the key (REL/FUNC labels per operation), the
resolution score of each step on its path (0 when the verifier's reply had no output values), and
its final-answer correctness from the offline scorer (run_stats/offline_score.py, not the judge).
agentflow.models.ir.reuse.score_store adds them to the nodes as per-key totals N, R, E and end.
The trees stay as they are, so runs with store.json and with the scored store follow the same nodes.

Writes, next to the store:
- store_scored.json: the scored store (--reuse-choice scheme1 and scheme2 need it);
- comparison_set.json: Q*, the questions whose C0 path passes a node with two or more children,
  fixed before any run of the experiment.

Run from test/ after the store has been built:
    python tree_reuse/score_store.py --label <C0 results label>
"""

import argparse
import json
import os
import sys
from collections import Counter

from agentflow.models.ir.reuse import comparison_set, score_store

TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_STATS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "run_stats")
TASKS = ["aime24", "amc23", "gameof24"]


def offline_scorers():
    sys.path.insert(0, RUN_STATS)
    from offline_score import SCORERS
    return SCORERS


def baseline_outputs(task: str, result_dir: str, scorer):
    """(task, index, output JSON or None, offline correctness or None) for every question of the benchmark."""
    with open(os.path.join(TEST_DIR, task, "data", "data.json")) as f:
        questions = len(json.load(f))
    for index in range(questions):
        path = os.path.join(result_dir, f"output_{index}.json")
        if not os.path.isfile(path):
            yield task, index, None, None
            continue
        with open(path) as f:
            output = json.load(f)
        yield task, index, output, scorer(output)["correct"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--label", required=True,
                        help="Label of the baseline run: its results are in <task>/results/<label>.")
    parser.add_argument("--store", default=None, help="Store to score (default: tree_reuse/<label>/store.json).")
    args = parser.parse_args()
    folder = os.path.join(TEST_DIR, "tree_reuse", args.label)
    store_path = args.store or os.path.join(folder, "store.json")
    out = os.path.join(os.path.dirname(store_path), "store_scored.json")
    q_star_path = os.path.join(os.path.dirname(store_path), "comparison_set.json")
    for path in (out, q_star_path):
        if os.path.exists(path):
            sys.exit(f"{path} already exists; remove it to score the store again.")
    with open(store_path) as f:
        store = json.load(f)
    if store.get("baseline_label") != args.label:
        sys.exit(f"{store_path} was built from {store.get('baseline_label')}, not {args.label}.")

    scorers = offline_scorers()
    outputs = [entry for task in TASKS
               for entry in baseline_outputs(task, os.path.join(TEST_DIR, task, "results", args.label), scorers[task])]
    scored = score_store(store, outputs)
    q_star = comparison_set(scored)

    eligible = [q for q in scored["questions"].values() if q["eligible"]]
    nodes = [n for t in scored["trees"].values() for i, n in t["nodes"].items() if "rows" in n]
    rows = sum(len(n["rows"]) for n in nodes)
    print(f"Scored {len(eligible)} eligible questions: {scored['scoring']['visits']} visits on {len(nodes)} nodes, "
          f"{rows} key rows ({rows / max(len(nodes), 1):.1f} per node); "
          f"verifier replies without output values: {scored['scoring']['verifier_failures']}")
    in_q_star = Counter(q.split("/")[0] for q in q_star)
    for task in TASKS:
        entries = [q for q in eligible if q["task"] == task]
        keys = {json.dumps(q["key"]) for q in entries}
        print(f"{task}: {len(entries)} eligible, {sum(q['offline_correct'] for q in entries)} correct (offline), "
              f"{len(keys)} distinct keys; comparison set Q*: {in_q_star[task]}")

    with open(out, "w") as f:
        json.dump(scored, f, indent=1, ensure_ascii=False)
    with open(q_star_path, "w") as f:
        json.dump({"baseline_label": args.label, "store": os.path.abspath(store_path),
                   "definition": "eligible questions whose C0 path passes a node (the root included) "
                                 "with two or more children",
                   "questions": q_star}, f, indent=1)
    print(f"Wrote {out} and {q_star_path} ({len(q_star)} questions)")


if __name__ == "__main__":
    main()
