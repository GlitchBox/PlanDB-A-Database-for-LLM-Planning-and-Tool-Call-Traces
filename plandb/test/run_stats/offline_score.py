"""Score every run of one or more labels without an LLM judge, and write the accuracies side by side
to a CSV (one column per run), next to the judge's verdicts where the run was judged.

Benchmarks scored (others are skipped):
- gameof24: the first arithmetic expression in the final answer section must use each of the
  question's four numbers exactly once, only + - * / and parentheses, and equal 24 exactly
  (computed with fractions). List numbers opening a line ("1. ") are not part of an expression.
  An answer section with no such expression ("no solution", or an expression that does not use the
  four numbers exactly once) is wrong, flagged "unparsed": the rest of the answer is not searched.
- aime24, amc23: the final integer must equal the reference: an <answer> tag, a \\boxed{}, a line
  holding only the number, a bold number, or the only number in the answer section; failing those,
  the last of several numbers (flagged "ambiguous"). Decimals equal to an integer count as that
  integer ("$50.00" is 50).
Answers that cannot be read are scored wrong and flagged with a status other than "ok"; the CSV
counts them so they can be checked by hand.

The CSV has one row per benchmark (and "all"), statistic, and one column per run. --details writes
every question's verdict (correct, judge, status, extracted, value) as JSON.

Run from test/ (standard library only):
    python run_stats/offline_score.py <label> [<label> ...] [--test-dir <dir> ...] [--out <file.csv>] [--details <file.json>]
Every label is looked up in every --test-dir, so runs kept in separate folders go in one CSV:
    python run_stats/offline_score.py baseline_local_qwen38_t0_fp0_mt8192 ir_reuse_local_qwen38_t0_fp0_mt8192 \\
        --test-dir reuse_exp/baseline_qwen38/test reuse_exp/test
"""

import argparse
import ast
import json
import os
import re
from collections import Counter, defaultdict
from fractions import Fraction

from runs import ALL, TEST_DIR, find_runs, outputs, write_csv


def answer_region(text):
    """Text after the last "Answer" heading, or the whole text if there is none."""
    hits = [m.end() for m in re.finditer(r"\banswer\b", text, flags=re.I)]
    return text[hits[-1]:] if hits else text


# ---------- GameOf24 ----------

def normalize_expr_text(text):
    t = text.replace("**", " ").replace("`", " ")
    for a in ("×", "✕", "∗", "·", "\\times", "\\cdot"):
        t = t.replace(a, "*")
    for a in ("÷", "\\div", "∕"):
        t = t.replace(a, "/")
    for a in ("−", "–", "—"):
        t = t.replace(a, "-")
    t = t.replace("\\left", "").replace("\\right", "")
    for a in ("\\(", "\\)", "\\[", "\\]", "$"):
        t = t.replace(a, " ")
    # \frac{a}{b} -> ((a)/(b)), innermost first
    pat = re.compile(r"\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}")
    while pat.search(t):
        t = pat.sub(r"((\1)/(\2))", t)
    t = t.replace("[", "(").replace("]", ")").replace("{", "(").replace("}", ")")
    # implicit multiplication: 8(1+1) or )( or )8
    t = re.sub(r"(\d)\s*\(", r"\1*(", t)
    t = re.sub(r"\)\s*\(", ")*(", t)
    t = re.sub(r"\)\s*(\d)", r")*\1", t)
    return t


def eval_fraction(expr):
    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            return a / b
        raise ValueError("unsupported")
    return ev(ast.parse(expr, mode="eval"))


# "1. " or "2) " opening a line: a list number, not part of an expression
LIST_MARKER = re.compile(r"^([ \t>*-]*)\d+[.)][ \t]+", flags=re.M)


def candidates(text):
    """Arithmetic runs of text with at least two numbers and an operator, in order of appearance."""
    out = []
    for m in re.finditer(r"[\d\. \t\+\-\*/\(\)]+", text):  # one line: expressions do not span lines
        # a period is part of the expression only as a decimal point; trailing operators and
        # stray markdown asterisks after the expression are not
        c = re.sub(r"\.(?!\d)", " ", m.group()).strip()
        c = re.sub(r"[\s\+\-\*/\(]+$", "", c)
        c = re.sub(r"^[\s\+\*/\)]+", "", c)
        c = re.sub(r"^-\s+(?=[\d(])", "", c)  # a list bullet, not a minus sign
        # drop unbalanced leading/trailing brackets
        while c and c.count("(") < c.count(")") and c.endswith(")"):
            c = c[:-1].strip()
        while c and c.count("(") > c.count(")") and c.startswith("("):
            c = c[1:].strip()
        nums = re.findall(r"\d+(?:\.\d+)?", c)
        if len(nums) >= 2 and re.search(r"[\+\-\*/]", c):
            out.append((c, nums))
    return out


def score_gameof24(output):
    numbers = sorted(int(x) for x in re.search(r"\[([\d,\s]+)\]", output["query"]).group(1).split(","))
    region = LIST_MARKER.sub("", answer_region(output.get("direct_output") or ""))
    matching = [c for c, n in candidates(normalize_expr_text(region))
                if all(float(x).is_integer() for x in n) and sorted(int(float(x)) for x in n) == numbers]
    if not matching:  # no answer, "no solution", or an expression that does not use the four numbers once
        return {"correct": False, "status": "unparsed", "extracted": None}
    expr = matching[0]  # the main answer comes first ("One valid expression is ... Others: ...")
    try:
        value = eval_fraction(expr)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return {"correct": False, "status": "unevaluable", "extracted": expr}
    return {"correct": value == 24, "status": "ok", "extracted": expr, "value": str(value)}


# ---------- AIME / AMC ----------

NUMBER = r"-?\d[\d,]*(?:\.\d+)?"


def to_number(s):
    """The number s holds ("96", "1,024", "**45**", "$50.00"): an int when it is whole, else a Fraction;
    None if s is not a single number."""
    s = s.replace("\\!", "").replace("\\$", "").replace("$", "").strip().strip("*").strip()
    if not re.fullmatch(NUMBER, s):
        return None
    v = Fraction(s.replace(",", ""))
    return int(v) if v.denominator == 1 else v


def found(v, ref, status="ok"):
    return {"correct": v == ref, "status": status, "extracted": v if isinstance(v, int) else str(float(v))}


def score_integer(output):
    text = output.get("direct_output") or ""
    ref = int(str(output["answer"]).strip())
    tags = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.S)
    if tags:
        v = to_number(tags[-1])
        if v is None:  # "x = 50", "50 dollars"
            v = to_number(re.sub(r"[^\d\-,.]", "", tags[-1]).strip("."))
        if v is not None:
            return found(v, ref)
    boxed = re.findall(r"\\boxed\{([^{}]*)\}", text)
    if boxed and to_number(boxed[-1]) is not None:
        return found(to_number(boxed[-1]), ref)
    region = answer_region(text)
    alone = [v for v in (to_number(line) for line in region.splitlines()) if v is not None]
    if alone:  # a line holding only the number
        return found(alone[0], ref)
    bold = [v for v in (to_number(b) for b in re.findall(r"\*\*\s*((?:\\?\$)?\s*" + NUMBER + r")\s*\*\*", region))
            if v is not None]
    if bold:
        return found(bold[-1], ref)
    distinct = list(dict.fromkeys(v for v in (to_number(x) for x in re.findall(NUMBER, region)) if v is not None))
    if len(distinct) == 1:
        return found(distinct[0], ref)
    if distinct:
        return found(distinct[-1], ref, "ambiguous (last of several numbers)")
    return {"correct": False, "status": "unparsed", "extracted": None}


SCORERS = {"aime24": score_integer, "amc23": score_integer, "gameof24": score_gameof24}


def judge_verdicts(test_dir, task, run):
    """{pid: True/False} from the LLM judge's finalresults_direct_output.json, or None if the run was not judged."""
    path = os.path.join(test_dir, task, "results", run, "finalresults_direct_output.json")
    try:
        with open(path) as f:
            return {str(pid): bool(r["true_false"]) for pid, r in json.load(f).items()}
    except (OSError, json.JSONDecodeError, KeyError, TypeError):
        return None


def main():
    parser = argparse.ArgumentParser(description="Score the runs of one or more labels without an LLM judge.")
    parser.add_argument("labels", nargs="+", help="e.g. ir_reuse_local_qwen38_t0_fp0_mt8192")
    parser.add_argument("--test-dir", nargs="+", default=[TEST_DIR],
                        help="folders holding <benchmark>/results; every label is looked up in each (default: this test/ folder)")
    parser.add_argument("--benchmarks", nargs="*", help=f"only these benchmarks (default: every one of {', '.join(SCORERS)} with a run)")
    parser.add_argument("--out", default=None, help="CSV file (default: <label>_offline_scores.csv, or offline_scores.csv for several labels)")
    parser.add_argument("--details", default=None, help="also write every question's verdict to this JSON file")
    args = parser.parse_args()

    wanted = [b for b in (args.benchmarks or SCORERS) if b in SCORERS]
    where, benchmarks = {}, set()  # run -> test dir
    for label in args.labels:
        for test_dir in args.test_dir:
            runs, found_in = find_runs(label, test_dir, wanted)
            for run in runs:
                if run in where and where[run] != test_dir:
                    raise SystemExit(f"Run {run} is in both {where[run]} and {test_dir}")
                where.setdefault(run, test_dir)
            benchmarks.update(found_in)
    if not where:
        raise SystemExit(f"No results folder named {' or '.join(args.labels)} (or <label>_*) under {', '.join(args.test_dir)}")
    runs, benchmarks = list(where), sorted(benchmarks)

    details = {}
    n = defaultdict(lambda: defaultdict(int))  # (benchmark, statistic) -> run -> count
    for run in runs:
        details[run] = {"test_dir": os.path.abspath(where[run]), "questions": {}}
        for task in benchmarks:
            judge = judge_verdicts(where[run], task, run)
            for index, d in outputs(where[run], task, run):
                r = SCORERS[task](d)
                r["judge"] = judge.get(str(d.get("pid"))) if judge else None
                details[run]["questions"][f"{task}/{index}"] = r
                n[(task, "questions")][run] += 1
                n[(task, "correct")][run] += r["correct"]
                if r["status"] != "ok":
                    n[(task, f"flagged: {r['status']}")][run] += 1
                if r["judge"] is not None:
                    n[(task, "judged")][run] += 1
                    n[(task, "judge correct")][run] += r["judge"]
                    n[(task, "offline correct, judge wrong")][run] += r["correct"] and not r["judge"]
                    n[(task, "offline wrong, judge correct")][run] += r["judge"] and not r["correct"]

    flags = sorted({k[1] for k in n if k[1].startswith("flagged: ")})
    rows, table = [], defaultdict(dict)  # table: run -> column -> printed cell
    for b in [ALL] + benchmarks:
        tasks = benchmarks if b == ALL else [b]
        have = [r for r in runs if all(n[(t, "questions")].get(r) for t in tasks)]
        total = lambda key, r: sum(n[(t, key)][r] for t in tasks)
        judged = [r for r in have if total("judged", r) == total("questions", r)]  # the judge scored every question
        accuracy = {r: 100 * total("correct", r) / total("questions", r) for r in have}
        rows.append(((b, "questions"), {r: total("questions", r) for r in have}))
        rows.append(((b, "correct"), {r: total("correct", r) for r in have}))
        rows.append(((b, "accuracy (%)"), accuracy))
        for r in have:
            table[r][b] = f"{total('correct', r)}/{total('questions', r)} ({accuracy[r]:.2f}%)"
        if b == ALL:
            mean = {r: sum(100 * n[(t, "correct")][r] / n[(t, "questions")][r] for t in tasks) / len(tasks) for r in have}
            rows.append(((b, "mean of benchmark accuracies (%)"), mean))
            for r in have:
                table[r]["mean"] = f"{mean[r]:.2f}%"
        rows.append(((b, "judge accuracy (%)"), {r: 100 * total("judge correct", r) / total("questions", r) for r in judged}))
        for key in ("offline correct, judge wrong", "offline wrong, judge correct"):
            rows.append(((b, key), {r: total(key, r) for r in judged}))
        for key in flags:
            rows.append(((b, key), {r: total(key, r) for r in have}))

    out = args.out or (f"{args.labels[0]}_offline_scores.csv" if len(args.labels) == 1 else "offline_scores.csv")
    write_csv(out, ["benchmark", "statistic"], rows, runs)
    if args.details:
        with open(args.details, "w") as f:
            json.dump({"method": __doc__.split("\n\n")[1], "runs": details}, f, indent=1)

    columns = benchmarks + [ALL, "mean"]
    print("| run | " + " | ".join(benchmarks) + " | all | mean of benchmarks |")
    print("|---" * (len(columns) + 1) + "|")
    for run in runs:
        print(f"| {run} | " + " | ".join(table[run].get(c, "") for c in columns) + " |")
    print(f"\nwrote {out}" + (f" and {args.details}" if args.details else ""))


if __name__ == "__main__":
    main()
