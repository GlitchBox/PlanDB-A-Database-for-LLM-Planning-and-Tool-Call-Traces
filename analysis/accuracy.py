"""Accuracy of the 14 runs, per run and per configuration (mean of its runs), for AIME24, AMC23, Game of 24
and all 370 questions. Every answer is scored offline, without an LLM, from the run's output JSONs with the
model-free rules of plandb/test/run_stats/offline_score.py:
  - Game of 24: the first arithmetic expression in the answer section must use each of the question's
    four numbers exactly once, only + - * / and parentheses, and equal 24 exactly (fractions);
  - AIME24, AMC23: the final integer (an <answer> tag, a \\boxed{}, a line holding only the number, a bold
    number, or the only number in the answer section) must equal the reference.
Each cell is "correct (accuracy %)".

With --verdicts <folder>, also writes one JSON per run with every question's verdict: the question, the
reference answer, what was read from the final answer, correct or not, the scorer's status, and the
reasoning (which rule found the answer and why it matches the reference or not). The verdicts are
computed step by step and checked against offline_score.SCORERS.

Run (standard library only):
    python analysis/accuracy.py <root> [--verdicts <folder>]
where <root> holds baseline/ and plandb/ with the runs' results (the repository, or paper_runs/).
"""

import argparse
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "lib"))
from report import RUNS, TASKS, QUESTIONS, number, percent, print_tables, run_outputs  # noqa: E402  (adds run_stats to the path)
from offline_score import (LIST_MARKER, NUMBER, SCORERS, answer_region, candidates, eval_fraction,  # noqa: E402
                           normalize_expr_text, to_number)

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
    """offline_score.score_gameof24, step by step, saying which expression was scored and why."""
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


# A note from checking a flagged verdict by hand, where the rule's reasoning alone is misleading.
E_OVER_2023 = "Hand check: the stated answer is e/2023, not 1; wrong."

EXPLAIN = {"aime24": explain_integer, "amc23": explain_integer, "gameof24": explain_gameof24}


def reference(task, output):
    if task == "gameof24":
        return {"reference": output.get("answer"),
                "reference_note": "example solutions; any expression using each number once and equal to 24 is correct"}
    return {"reference": int(str(output["answer"]).strip())}


def score_run(root, test_dir, folder):
    questions, counts = {}, Counter()
    for task in TASKS:
        for index, output in run_outputs(root, test_dir, folder, task):
            v = EXPLAIN[task](output)
            check = SCORERS[task](output)
            if (check["correct"], check["status"], str(check["extracted"])) != (v["correct"], v["status"], str(v["extracted"])):
                raise SystemExit(f"{folder} {task}/{index}: explanation {v} differs from the scorer {check}")
            region = answer_region(output.get("direct_output") or "")
            key = f"{task}/{index}"
            note = E_OVER_2023 if key == "amc23/8" and re.search(r"\\frac\{e\}\{2023\}", region) else None
            weak = not v["correct"] and v["status"] == "ok" and re.search(r"line holding|bold|only number", v["reasoning"])
            questions[key] = {
                "question": output.get("query"), **reference(task, output),
                "extracted": v["extracted"], **({"value": v["value"]} if "value" in v else {}),
                "correct": v["correct"], "status": v["status"],
                "reasoning": v["reasoning"] + (f" {note}" if note else ""),
                "hand_checked": bool(v["status"] != "ok" or weak),
                "answer_section": short(region, 600),
            }
            counts[task] += v["correct"]
    return questions, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="the folder holding baseline/ and plandb/ with the runs' results")
    parser.add_argument("--verdicts", help="also write every question's verdict, one JSON per run, to this folder")
    args = parser.parse_args()

    values = {}
    for config, test_dir, folder in RUNS:
        questions, counts = score_run(args.root, test_dir, folder)
        values[folder] = {**counts, "all": sum(counts.values())}
        if args.verdicts:
            os.makedirs(args.verdicts, exist_ok=True)
            summary = {b: f"{values[folder][b]}/{n}" for b, n in QUESTIONS.items()}
            with open(os.path.join(args.verdicts, f"{folder}.json"), "w") as f:
                json.dump({"run": folder, "configuration": config, "outputs": os.path.join(args.root, test_dir),
                           "scorer": "plandb/test/run_stats/offline_score.py rules (offline, model-free)",
                           "summary": summary, "questions": questions}, f, indent=1, ensure_ascii=False)

    print_tables("Accuracy: correct answers (accuracy %)", values,
                 lambda c, b: f"{number(c)} ({percent(c, QUESTIONS[b])}%)")


if __name__ == "__main__":
    main()
