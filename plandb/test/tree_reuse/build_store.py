"""Build the merged store of abstraction trees for the tree reuse experiment from the baseline run.

Every question of the scored baseline run (C0) with a valid abstract query and at least one tree node
contributes its path; paths with the same fingerprint are merged into one tree, identical steps
becoming one node that lists the questions that took it (agentflow.models.ir.reuse.build_store).
Tools are kept under the names the run recorded; steps whose tool was not recognised are skipped.
The store keeps no concrete values. Whether each question was answered correctly is kept for the
analysis; reuse never looks at it. It comes from the offline scorer (run_stats/offline_score.py, the
default, which needs no LLM) or, with --scorer judge, from the LLM judge's
finalresults_direct_output.json (SCORE=1). A question is eligible only if it was scored; the offline
scorer scores every output, so both give the same eligible questions whenever the judge scored every
output.

With --bindings, each edge also keeps the REL/FUNC values of the operations the step covered, as part
of the node id, and operations are numbered in store numbering (ties broken by those values).

Writes --out (default tree_reuse/<label>/store.json, or store_bindings.json with --bindings), and prints
per benchmark how many questions are eligible, why the others are not, and the predicted hits in
experiments "other" and "all": questions that could take a first step another question took, or any
first step (with --bindings, only steps whose values match the question's; tools and readiness are
not checked).

Run from test/ after the baseline (C0) has finished:
    python tree_reuse/build_store.py --label <baseline results label> [--bindings] [--scorer offline|judge]
"""

import argparse
import json
import os
import re
import sys
from collections import Counter

from agentflow.models.ir.reuse import build_store

TEST_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUN_STATS = os.path.join(TEST_DIR, "run_stats")
TASKS = ["aime24", "amc23", "gameof24"]


def offline_scorers():
    sys.path.insert(0, RUN_STATS)
    from offline_score import SCORERS
    return SCORERS


def baseline_outputs(task: str, result_dir: str, scorer: str = "offline"):
    """(task, index, output JSON or None, correct or None) for every question of the benchmark."""
    with open(os.path.join(TEST_DIR, task, "data", "data.json")) as f:
        questions = len(json.load(f))
    if scorer == "judge":
        scores_path = os.path.join(result_dir, "finalresults_direct_output.json")
        if not os.path.isfile(scores_path):
            sys.exit(f"{scores_path} is missing: score the baseline run first (SCORE=1), or use --scorer offline.")
        with open(scores_path) as f:
            scores = json.load(f)
    else:
        score_offline = offline_scorers()[task]
    for index in range(questions):
        path = os.path.join(result_dir, f"output_{index}.json")
        if not os.path.isfile(path):
            yield task, index, None, None
            continue
        with open(path) as f:
            output = json.load(f)
        if scorer == "judge":
            score = scores.get(str(output.get("pid", index)))
            yield task, index, output, (bool(score["true_false"]) if score is not None else None)
        else:
            yield task, index, output, bool(score_offline(output)["correct"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--label", required=True,
                        help="Label of the baseline run: its results are in <task>/results/<label>.")
    parser.add_argument("--bindings", action="store_true",
                        help="Keep the REL/FUNC values of each step on its edge (part of the node id).")
    parser.add_argument("--scorer", choices=["offline", "judge"], default="offline",
                        help="Where each question's correctness comes from: the offline scorer (default) or the "
                             "LLM judge's finalresults_direct_output.json (needs SCORE=1 during the baseline run).")
    parser.add_argument("--out", default=None,
                        help="Store file (default: tree_reuse/<label>/store.json, or store_bindings.json with --bindings).")
    args = parser.parse_args()
    out = args.out or os.path.join(TEST_DIR, "tree_reuse", args.label,
                                   "store_bindings.json" if args.bindings else "store.json")
    if os.path.exists(out):
        sys.exit(f"{out} already exists; remove it or choose another --out.")

    outputs = [entry for task in TASKS
               for entry in baseline_outputs(task, os.path.join(TEST_DIR, task, "results", args.label), args.scorer)]
    store = build_store(args.label, outputs, bindings=args.bindings)
    print(f"Store {'with' if args.bindings else 'without'} bindings; correctness from the {args.scorer} scorer")

    for task in TASKS:
        entries = [q for q in store["questions"].values() if q["task"] == task]
        eligible = [q for q in entries if q["eligible"]]
        fingerprints = {q["fingerprint"] for q in eligible}
        skipped = sum(len(q.get("skipped_steps") or []) for q in eligible)
        print(f"{task}: {len(entries)} questions, {len(eligible)} eligible, {len(fingerprints)} distinct fingerprints; "
              f"predicted hits in experiment other: {sum(1 for q in entries if q['predicted_hit']['other'])}, "
              f"all: {sum(1 for q in entries if q['predicted_hit']['all'])}; "
              f"steps skipped (tool not recognised): {skipped}")
        if args.bindings:
            orders = [q["value_order"] for q in entries if "value_order" in q]
            print(f"    value ordering changed the operation order of {sum(o['changed'] for o in orders)} questions; "
                  f"fingerprint check failed for {sum(not o['fingerprint_ok'] for o in orders)}")
        reasons = Counter(re.sub(r" at step \d+", "", q["reason"]) for q in entries if not q["eligible"])
        for reason, count in reasons.most_common():
            print(f"    not eligible ({reason}): {count}")
    nodes = sum(len(t["nodes"]) - 1 for t in store["trees"].values())
    print(f"Store: {len(store['trees'])} trees, {nodes} nodes")

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(store, f, indent=1, ensure_ascii=False)
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
