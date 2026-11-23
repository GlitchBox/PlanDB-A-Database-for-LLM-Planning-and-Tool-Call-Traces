"""Per-question verdicts and the accuracy table of the reuse and backtracking experiments, scored
offline from the output JSONs (offline_score.py's rules, no LLM judge).

For every run, one JSON with a verdict for each of the 370 questions: the question, the reference
answer, what was read from the final answer, correct or not, the scorer's status, and the reasoning
(which rule found the answer, and why it matches the reference or not). The verdicts are
computed with the same steps as offline_score.SCORERS, and checked against them.

Runs: RUNS below, the 14 runs of the artifact (Baseline, C0 and the six reuse configurations twice), in
this repository's layout: root is the repository's folder, the baseline's results are in
baseline/test/<benchmark>/results/<folder> and the IR runs' in plandb/test/<benchmark>/results/<folder>.
The other analysis scripts (calls_tables.py, inference_time.py, output_layout_tokens.py and
analysis/cost_bars.py) take their runs from here too.

Run from plandb/test/ (standard library only):
    python run_stats/verdicts.py <repository folder> --out <folder for the JSONs>
"""

import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from offline_score import (LIST_MARKER, NUMBER, SCORERS, answer_region, candidates, eval_fraction,  # noqa: E402
                           judge_verdicts, normalize_expr_text, to_number)
from runs import outputs  # noqa: E402

LABEL = "ir_reuse_local_qwen38_t0_fp0_mt8192"
BASELINE = "baseline/test"  # under the repository folder
PLANDB = "plandb/test"
RUNS = [  # (configuration, test dir under the root, results folder)
    ("B", BASELINE, "baseline_local_qwen38_t0_fp0_mt8192"),
    ("C0", PLANDB, LABEL),
    ("C_all", PLANDB, LABEL + "_all-run1"),
    ("C_all", PLANDB, LABEL + "_all-run2"),
    ("C_all_bt", PLANDB, LABEL + "_all-bt-run1"),
    ("C_all_bt", PLANDB, LABEL + "_all-bt-run2"),
    ("C_sch1", PLANDB, LABEL + "_all-scheme1-run1"),
    ("C_sch1", PLANDB, LABEL + "_all-scheme1-run2"),
    ("C_sch1_bt", PLANDB, LABEL + "_all-scheme1-bt-run1"),
    ("C_sch1_bt", PLANDB, LABEL + "_all-scheme1-bt-run2"),
    ("C_sch2", PLANDB, LABEL + "_all-scheme2-run1"),
    ("C_sch2", PLANDB, LABEL + "_all-scheme2-run2"),
    ("C_sch2_bt", PLANDB, LABEL + "_all-scheme2-bt-run1"),
    ("C_sch2_bt", PLANDB, LABEL + "_all-scheme2-bt-run2"),
]
TASKS = {"aime24": 30, "amc23": 40, "gameof24": 300}


def short(s, n=160):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[:n - 1] + "…"


def no_answer_note(text):
    return "The run produced no final answer. " if not text.strip() else ""


def explain_integer(output):
    """offline_score.score_integer, step by step, saying which rule read the answer."""
    text = output.get("direct_output") or ""
    ref = int(str(output["answer"]).strip())
    notes = []

    def verdict(v, rule, status="ok"):
        ok = v == ref
        shown = v if isinstance(v, int) else str(float(v))
        reason = (f"{' '.join(notes)}Read {shown} from {rule}. The reference is {ref}: "
                  f"{'they match, correct' if ok else 'they differ, wrong'}.")
        return {"correct": ok, "status": status, "extracted": shown, "reasoning": reason.strip()}

    tags = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.S)
    if tags:
        v = to_number(tags[-1])
        if v is None:
            v = to_number(re.sub(r"[^\d\-,.]", "", tags[-1]).strip("."))
            if v is not None:
                return verdict(v, f"the last <answer> tag (\"{short(tags[-1], 80)}\", the number in it)")
            notes.append(f"The last <answer> tag holds \"{short(tags[-1], 80)}\", which is not a single number.")
        else:
            return verdict(v, "the last <answer> tag")
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed and to_number(boxed[-1]) is not None:
        return verdict(to_number(boxed[-1]), "the last \\boxed{}")
    if boxed:
        notes.append(f"The last \\boxed{{}} holds \"{short(boxed[-1], 80)}\", not a single number.")
    region = answer_region(text)
    alone = [v for v in (to_number(line) for line in region.splitlines()) if v is not None]
    if alone:
        return verdict(alone[0], "a line holding only that number in the answer section")
    bold = [v for v in (to_number(b) for b in re.findall(r"\*\*\s*((?:\\?\$)?\s*" + NUMBER + r")\s*\*\*", region))
            if v is not None]
    if bold:
        return verdict(bold[-1], "the last bold number in the answer section")
    distinct = list(dict.fromkeys(v for v in (to_number(x) for x in re.findall(NUMBER, region)) if v is not None))
    if len(distinct) == 1:
        return verdict(distinct[0], "the only number in the answer section")
    if distinct:
        listed = ", ".join(str(x) for x in distinct[-6:])
        return verdict(distinct[-1], f"the last of several numbers in the answer section (… {listed}; no tag, "
                                     "box, lone or bold number marks the answer)", "ambiguous (last of several numbers)")
    reason = (f"{no_answer_note(text)}{' '.join(notes)} No number in the answer section, so no answer can be read: "
              f"wrong (the reference is {ref}).")
    return {"correct": False, "status": "unparsed", "extracted": None, "reasoning": " ".join(reason.split())}


def explain_gameof24(output):
    """offline_score.score_gameof24, step by step, saying which expression was judged and why."""
    numbers = sorted(int(x) for x in re.search(r"\[([\d,\s]+)\]", output["query"]).group(1).split(","))
    text = output.get("direct_output") or ""
    region = LIST_MARKER.sub("", answer_region(text))
    found = candidates(normalize_expr_text(region))
    matching = [c for c, n in found
                if all(float(x).is_integer() for x in n) and sorted(int(float(x)) for x in n) == numbers]
    if not matching:
        claims_none = re.search(r"\bno (valid |such )?(arithmetic )?(solution|expression)|not possible|impossible|unsolvable",
                                region, flags=re.I)
        if not found and claims_none:
            example = (output.get("answer") or ["?"])[0]
            why = (f"the answer says no expression exists, but one does (for example {example}), "
                   "and the answer section has no arithmetic expression")
        elif not found:
            why = "there is no arithmetic expression in the answer section"
        else:
            used = "; ".join(f"\"{c}\" uses {sorted(float(x) if not float(x).is_integer() else int(float(x)) for x in n)}"
                             for c, n in found[:3])
            why = f"no expression in the answer section uses each of {numbers} exactly once ({used})"
        return {"correct": False, "status": "unparsed", "extracted": None,
                "reasoning": f"{no_answer_note(text)}Wrong: {why}."}
    expr = matching[0]
    try:
        value = eval_fraction(expr)
    except (ValueError, SyntaxError, ZeroDivisionError) as e:
        return {"correct": False, "status": "unevaluable", "extracted": expr,
                "reasoning": f"The first expression using {numbers} exactly once, \"{expr}\", cannot be evaluated "
                             f"({type(e).__name__}): wrong."}
    ok = value == 24
    return {"correct": ok, "status": "ok", "extracted": expr, "value": str(value),
            "reasoning": f"The first expression in the answer section that uses each of {numbers} exactly once is "
                         f"\"{expr}\"; it equals {value} exactly, {'which is 24: correct' if ok else 'not 24: wrong'}."}


# Notes from checking the flagged verdicts by hand, where the rule's reasoning alone is misleading.
CUT_OFF = "Hand check: the reply stops mid-reasoning and never states an answer (cut off at the output limit); wrong."
# Notes from the hand checks of the paper's runs were keyed here by (run suffix, question); they describe
# those runs' answers only, so none is attached to new runs.
HAND_NOTES = {}
E_OVER_2023 = "Hand check: the stated answer is e/2023, not 1; wrong."

EXPLAIN = {"aime24": explain_integer, "amc23": explain_integer, "gameof24": explain_gameof24}


def reference(task, output):
    if task == "gameof24":
        return {"reference": output.get("answer"),
                "reference_note": "example solutions; any expression using each number once and equal to 24 is correct"}
    return {"reference": int(str(output["answer"]).strip())}


def score_run(root, test_dir, folder):
    questions, counts = {}, Counter()
    for task, n in TASKS.items():
        judge = judge_verdicts(os.path.join(root, test_dir), task, folder)
        seen = 0
        for index, output in outputs(os.path.join(root, test_dir), task, folder):
            seen += 1
            v = EXPLAIN[task](output)
            check = SCORERS[task](output)
            if (check["correct"], check["status"], str(check["extracted"])) != (v["correct"], v["status"], str(v["extracted"])):
                raise SystemExit(f"{folder} {task}/{index}: explanation {v} differs from the scorer {check}")
            region = answer_region(output.get("direct_output") or "")
            key = f"{task}/{index}"
            note = HAND_NOTES.get((folder[len(LABEL):], key))
            if key == "amc23/8" and re.search(r"\\frac\{e\}\{2023\}", region):
                note = E_OVER_2023
            weak = not v["correct"] and v["status"] == "ok" and re.search(r"line holding|bold|only number", v["reasoning"])
            questions[key] = {
                "question": output.get("query"), **reference(task, output),
                "extracted": v["extracted"], **({"value": v["value"]} if "value" in v else {}),
                "correct": v["correct"], "status": v["status"],
                "reasoning": v["reasoning"] + (f" {note}" if note else ""),
                "hand_checked": bool(v["status"] != "ok" or weak),
                "answer_section": short(region, 600),
                **({"llm_judge": judge.get(str(output.get("pid")))} if judge else {}),
            }
            counts[task] += v["correct"]
        if seen != n:
            raise SystemExit(f"{folder}: {seen} outputs for {task}, expected {n}")
    return questions, counts


def cell(c, n, runs):
    c /= runs
    return f"{c:g} ({100 * c / n:.1f}%)" if runs == 1 else f"{c:.1f} ({100 * c / n:.1f}%)"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="the repository folder (holding baseline/ and plandb/)")
    parser.add_argument("--out", required=True, help="folder for the per-run verdict JSONs")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    totals, flagged = {}, Counter()
    for config, test_dir, folder in RUNS:
        questions, counts = score_run(args.root, test_dir, folder)
        summary = {t: f"{counts[t]}/{n}" for t, n in TASKS.items()}
        summary["all"] = f"{sum(counts.values())}/{sum(TASKS.values())}"
        with open(os.path.join(args.out, f"{folder}.json"), "w") as f:
            json.dump({"run": folder, "configuration": config, "outputs": os.path.join(args.root, test_dir),
                       "scorer": "run_stats/offline_score.py rules (no LLM judge)", "summary": summary,
                       "questions": questions}, f, indent=1, ensure_ascii=False)
        totals.setdefault(config, []).append(counts)
        flagged[folder] = sum(q["status"] != "ok" for q in questions.values())
        print(f"{folder}: {summary}, flagged {flagged[folder]}")

    n_all = sum(TASKS.values())
    print("\n| Experiments | Runs | AIME24 (30) | AMC23 (40) | GameOf24 (300) | Mean accuracy (370) |")
    print("|---|---|---|---|---|---|")
    for config, runs in totals.items():
        cells = [cell(sum(c[t] for c in runs), n, len(runs)) for t, n in TASKS.items()]
        cells.append(cell(sum(sum(c.values()) for c in runs), n_all, len(runs)))
        print(f"| {config} | {len(runs)} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
