"""Estimate the output tokens that count_tokens.py misses on the IR branches because it counts
structured replies as one-line JSON, while the model writes its JSON over several lines.

The IR branches save a structured reply as str() of the parsed Pydantic object, which keeps the values
but not the model's whitespace. count_tokens.question_tokens rebuilds each reply with json.dumps on
one line. This script runs that same code three times per question, changing only the layout that
json.dumps writes:
  - one line: what count_tokens.py counts;
  - indented: json.dumps(indent=2), every key and list item on its own line, two spaces per level;
  - top level unindented: the same, but the top-level keys start at column 0.
Per reply, the extra tokens of a layout are its tokens minus the one-line tokens; they are summed over
all replies. Replies counted as exactly the output limit (cut off) or as free text are the same in
every layout, so they add 0. Final answers are free text and add 0. Input tokens are not counted.

Which layout the model used is read from the replies saved as the model wrote them (those that failed
to parse; in these runs all were cut off): each line's indentation is compared with its JSON nesting
depth, and a reply counts for a layout if all its nested lines match it. The best estimate weights
the two layouts per call by those shares. It assumes the replies that parsed used the layouts in the
same shares as the ones that did not (which cannot be checked: the replies that parsed lost their
whitespace).

Then per_configuration splits the best estimate by configuration, one table per benchmark (AIME24,
AMC23, GameOf24, all 370 questions): each run's extra tokens per call, weighted with the layout
shares pooled over all runs (the layout is the model's habit with a given prompt and schema, the same
in every configuration, and per configuration the raw replies are too few to give stable shares),
then averaged over the configuration's runs; the adjusted output is the counted output plus the
extra tokens. With --tokens-csv (count_tokens.py CSVs), the tables also give the input tokens, which
need no adjustment (prompts are saved as sent), and the baseline B when its CSV is given; the
script's counted output must then equal the CSV's, run by run and benchmark by benchmark.

Runs: verdicts.RUNS without B (the IR runs; B's engine ignores response_format, so its replies are
saved as written and counted exactly).

Run from plandb/test/ (needs a tokenizer: transformers with --tokenizer, or the tokenizers library with
--tokenizer-file):
    python run_stats/output_layout_tokens.py <repository folder> [--tokenizer Qwen/Qwen3.8-27B]
    python run_stats/output_layout_tokens.py <repository folder> --tokenizer-file <tokenizer.json>
add, for the input tokens and B (the CSVs that count_tokens.py wrote for the runs):
    --tokens-csv <root>/analysis/output/tokens/ir_reuse_local_qwen38_t0_fp0_mt8192_tokens.csv \\
                 <root>/analysis/output/tokens/baseline_local_qwen38_t0_fp0_mt8192_tokens.csv
"""

import argparse
import csv
import json
import os
import re
import sys
import types
from collections import defaultdict
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import count_tokens as C  # noqa: E402
from runs import outputs  # noqa: E402
from verdicts import RUNS, TASKS  # noqa: E402

ONE_LINE, INDENTED, TOP = "one line", "indented", "top level unindented"
ALL = "all"
NAMES = {"aime24": "AIME24 (30 questions)", "amc23": "AMC23 (40 questions)", "gameof24": "GameOf24 (300 questions)",
         ALL: "all 370 questions"}
STRUCTURED = ["planner: query analysis", "planner: next step", "verifier", "executor"]
RESPONSE_KEY = re.compile(r"(action_predictor|verifier|tool_commander)_(\d+)_response")
CALL = {"action_predictor": "planner: next step", "verifier": "verifier", "tool_commander": "executor"}


def top_unindented(o, **kw):
    """json.dumps(indent=2), but the top-level keys start at column 0."""
    return "\n".join(line[2:] if line.startswith("  ") else line
                     for line in json.dumps(o, indent=2, **kw).split("\n"))


DUMPS = {
    ONE_LINE: json.dumps,
    INDENTED: lambda o, **kw: json.dumps(o, indent=2, **kw),
    TOP: top_unindented,
}


@contextmanager
def layout(name):
    """Make count_tokens.py write its rebuilt JSON in this layout (it calls json.dumps through its
    module global json)."""
    saved = C.json
    C.json = types.SimpleNamespace(loads=json.loads, JSONDecodeError=json.JSONDecodeError, dumps=DUMPS[name])
    try:
        yield
    finally:
        C.json = saved


class OutputTokens:
    """count_tokens.Counter.reply with the model's tokenizer; prompts are not counted (0)."""

    def __init__(self, tokenizer, tokenizer_file):
        if tokenizer_file:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(tokenizer_file)
            self.encode = lambda text: len(tok.encode(text, add_special_tokens=False).ids)
        else:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(tokenizer)
            self.encode = lambda text: len(tok.encode(text, add_special_tokens=False))

    def prompt(self, user):
        return 0

    def reply(self, text, limit, finished=True):
        return min(self.encode(text) + (1 if finished else 0), limit)


def raw_replies(d):
    """[(call, text)] of the structured replies saved as the model wrote them (parse failed)."""
    raw = []
    for key, value in d.items():
        m = RESPONSE_KEY.fullmatch(key)
        if not m or not isinstance(value, str):
            continue
        if m.group(1) == "action_predictor" and not d.get(f"action_predictor_{m.group(2)}_prompt"):
            continue  # forced from a stored tree: no model reply
        call = CALL[m.group(1)]
        if C.parse_str_model(value, C.FIELDS[call]) is None:
            raw.append((call, value))
    if "query_analysis" in d:
        text, fields = C.split_analysis(d.get("query_analysis") or "")
        if fields is None:
            raw.append(("planner: query analysis", text))
    return [(call, t) for call, t in raw if t.lstrip().startswith(("{", "```"))]


def reply_layout(text):
    """INDENTED, TOP or None (mixed, other, or one line), from the indent of every line that starts
    inside an object or list, compared with its nesting depth (strings skipped)."""
    s = text.strip().strip("`").removeprefix("json").strip()
    kinds, depth, in_str, esc = set(), 0, False, False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        elif ch == "\n":
            rest = s[i + 1:]
            body = rest.lstrip(" ")
            if not body or body[0] == "\n":
                continue
            level = depth - (1 if body[0] in "}]" else 0)
            if level < 1:
                continue
            indent = len(rest) - len(body)
            kinds.add(INDENTED if indent == 2 * level else TOP if indent == 2 * (level - 1) else "other")
    return kinds.pop() if len(kinds) == 1 and "other" not in kinds else None


def label_limit(folder):
    m = re.search(r"_mt(\d+)", folder)
    if not m:
        raise SystemExit(f"{folder}: no _mt<n> in the run name, so no output limit")
    return int(m.group(1))


def new_totals():
    return defaultdict(lambda: defaultdict(int))


def measure(root, counter):
    """(questions, {call: {layout: total}}, {call: replies}, {call: {layout: raw replies}}, per run), where per run
    is [(configuration, folder, {benchmark: questions}, {benchmark: {call: {layout: total}}})] in the order of RUNS,
    with the benchmarks of TASKS and ALL (all of them)."""
    totals = new_totals()
    replies = defaultdict(int)
    shares = defaultdict(lambda: defaultdict(int))
    questions = 0
    per_run = []
    for config, test_dir, folder in RUNS:
        if config == "B":
            continue
        limit = label_limit(folder)
        run_totals, run_questions = defaultdict(new_totals), defaultdict(int)
        for task in TASKS:
            for _, d in outputs(os.path.join(root, test_dir), task, folder):
                questions += 1
                for bench in (task, ALL):
                    run_questions[bench] += 1
                counted = {}
                for name in DUMPS:
                    with layout(name):
                        counted[name] = C.question_tokens(counter, d, None, limit, defaultdict(int))
                for call, pairs in counted[ONE_LINE].items():
                    for k, (_, out) in enumerate(pairs):
                        if out is None:
                            continue
                        replies[call] += 1
                        for name in DUMPS:
                            totals[call][name] += counted[name][call][k][1]
                            for bench in (task, ALL):
                                run_totals[bench][call][name] += counted[name][call][k][1]
                for call, text in raw_replies(d):
                    shares[call][reply_layout(text) or "mixed or other"] += 1
        per_run.append((config, folder, run_questions, run_totals))
    return questions, totals, replies, shares, per_run


def best_estimate(call_totals, call_shares):
    """Extra tokens over the one-line count: the two layouts' extras weighted by the call's layout shares."""
    base = call_totals[ONE_LINE]
    extra = {name: call_totals[name] - base for name in (INDENTED, TOP)}
    a, b = call_shares[INDENTED], call_shares[TOP]
    return (a * extra[INDENTED] + b * extra[TOP]) / (a + b) if a + b else extra[INDENTED]


def read_token_csvs(paths):
    """{(run folder, benchmark, "input" or "output"): total tokens of all calls} from count_tokens.py CSVs."""
    totals = {}
    for path in paths:
        with open(path, newline="") as f:
            rows = list(csv.reader(f))
        for row in rows[1:]:
            if row[1] == "all calls" and row[3] == "total tokens":
                for folder, cell in zip(rows[0][4:], row[4:]):
                    if cell:
                        totals[(folder, row[0], row[2])] = float(cell)
    return totals


def tokens_text(x):
    return f"{x / 1e6:.2f}M" if x >= 1e6 else f"{x / 1e3:.1f}K"


def per_configuration(per_run, shares, csv_totals=None):
    """Print the best estimate per configuration, one table per benchmark (AIME24, AMC23, GameOf24, all): per run,
    each call's extra tokens weighted by the layout shares pooled over all runs (shares), then the mean over the
    configuration's runs. Adjusted output = counted output + the extra tokens. With csv_totals (read_token_csvs),
    also the input tokens, which need no adjustment (the prompts are saved as sent), and B (counted exactly: its
    replies are saved as written); the script's counted output must match the CSV's."""
    configs = defaultdict(list)
    for config, folder, questions, run_totals in per_run:
        per_bench = {}
        for bench, bench_totals in run_totals.items():
            extra = {call: best_estimate(bench_totals[call], shares[call]) for call in STRUCTURED}
            base = sum(bench_totals[call][ONE_LINE] for call in [*STRUCTURED, "planner: final answer"])
            if csv_totals and abs(base - csv_totals[(folder, bench, "output")]) > 0.5:
                raise SystemExit(f"{folder}/{bench}: counted output {base:,} differs from the CSV's "
                                 f"{csv_totals[(folder, bench, 'output')]:,.0f}")
            inp = csv_totals[(folder, bench, "input")] if csv_totals else None
            per_bench[bench] = (questions[bench], inp, base, extra)
        configs[config].append(per_bench)

    def mean(values):
        return sum(values) / len(values)

    baseline = next(folder for config, _, folder in RUNS if config == "B")
    with_b = bool(csv_totals) and (baseline, ALL, "output") in csv_totals
    for bench in [*TASKS, ALL]:
        print(f"\n### Output tokens missed by the one-line count, per configuration, {NAMES[bench]} "
              "(best estimate with the pooled layout shares; mean over runs)\n")
        print("| Configuration | Runs | " + ("Input | " if csv_totals else "") + "Output counted | "
              + " | ".join(f"+ {call}" for call in STRUCTURED) + " | + all calls | Output adjusted | + per question |")
        print("|---|---|" + ("---|" if csv_totals else "") + "---|" * (len(STRUCTURED) + 4))
        if with_b:
            inp, out = csv_totals[(baseline, bench, "input")], csv_totals[(baseline, bench, "output")]
            print(f"| B | 1 | {tokens_text(inp)} | {tokens_text(out)} | " + " | ".join("0" for _ in STRUCTURED)
                  + f" | 0 (0.00%) | {tokens_text(out)} | 0.0 |")
        for config, runs in configs.items():
            rows = [r[bench] for r in runs]
            base = mean([b for _, _, b, _ in rows])
            extra = {call: mean([e[call] for _, _, _, e in rows]) for call in STRUCTURED}
            added = sum(extra.values())
            per_question = mean([sum(e.values()) / q for q, _, _, e in rows])
            inp = f"{tokens_text(mean([i for _, i, _, _ in rows]))} | " if csv_totals else ""
            print(f"| {config} | {len(runs)} | {inp}{tokens_text(base)} | "
                  + " | ".join(tokens_text(extra[call]) for call in STRUCTURED)
                  + f" | {tokens_text(added)} ({100 * added / base:.2f}%) | {tokens_text(base + added)} | {per_question:.1f} |")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", help="the repository folder (holding baseline/ and plandb/)")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.8-27B", help="tokenizer name for transformers")
    parser.add_argument("--tokenizer-file", help="tokenizer.json for the tokenizers library (instead of --tokenizer)")
    parser.add_argument("--tokens-csv", nargs="+", help="count_tokens.py CSVs of the runs, for the input tokens "
                                                        "(and B) in the per-configuration tables")
    args = parser.parse_args()

    questions, totals, replies, shares, per_run = measure(args.root, OutputTokens(args.tokenizer, args.tokenizer_file))

    print(f"### Raw replies by layout (saved as the model wrote them)\n\n| Call | {INDENTED} | {TOP} | mixed or other |\n|---|---|---|---|")
    for call in STRUCTURED:
        print(f"| {call} | {shares[call][INDENTED]} | {shares[call][TOP]} | {shares[call]['mixed or other']} |")

    print(f"\n### Output tokens missed by the one-line count ({questions:,} questions)\n")
    print(f"| Call | Replies | One line (counted) | {INDENTED} | {TOP} | Best estimate | per reply | per question |")
    print("|---|---|---|---|---|---|---|---|")
    sums = defaultdict(float)
    for call in [*STRUCTURED, "planner: final answer"]:
        base = totals[call][ONE_LINE]
        extra = {name: totals[call][name] - base for name in (INDENTED, TOP)}
        best = best_estimate(totals[call], shares[call])
        for key, value in ((ONE_LINE, base), (INDENTED, extra[INDENTED]), (TOP, extra[TOP]), ("best", best)):
            sums[key] += value

        def cell(x):
            return f"+{x:,.0f} ({100 * x / base:.2f}%)" if base else "0"
        n = replies[call]
        per_reply = f"{best / n:.1f}" if n and call != "planner: final answer" else "0"
        print(f"| {call} | {n:,} | {base:,} | {cell(extra[INDENTED])} | {cell(extra[TOP])} | {cell(best)} | "
              f"{per_reply} | {best / questions:.1f} |")
    base = sums[ONE_LINE]
    print(f"| all calls | {sum(replies.values()):,} | {base:,.0f} | " + " | ".join(
        f"+{sums[k]:,.0f} ({100 * sums[k] / base:.2f}%)" for k in (INDENTED, TOP, "best"))
        + f" | | {sums['best'] / questions:.1f} |")

    per_configuration(per_run, shares, read_token_csvs(args.tokens_csv) if args.tokens_csv else None)


if __name__ == "__main__":
    main()
