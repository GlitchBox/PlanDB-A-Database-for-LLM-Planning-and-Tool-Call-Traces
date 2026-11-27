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

The layout shares are pooled over all IR runs (the layout is the model's habit with a given prompt and
schema, the same in every configuration, and per run the raw replies are too few to give stable shares).
analysis/output_tokens.py adds each run's best estimate to its counted output tokens.

Runs: report.RUNS without Baseline (the IR runs; the baseline's engine ignores response_format, so its
replies are saved as written and counted exactly). Needs a tokenizer: transformers (OutputTokens with a
tokenizer name) or the tokenizers library (with a tokenizer.json).
"""

import json
import os
import re
import sys
import types
from collections import defaultdict
from contextlib import contextmanager

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from report import RUNS, TASKS  # noqa: E402  (adds plandb/test/run_stats to the path)
import count_tokens as C  # noqa: E402
from runs import outputs  # noqa: E402

ONE_LINE, INDENTED, TOP = "one line", "indented", "top level unindented"
ALL = "all"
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
        if config == "Baseline":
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
