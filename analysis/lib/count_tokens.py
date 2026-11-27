"""Count input and output tokens of every agent LLM call in every run of a label, with the model's
own tokenizer, and write them side by side to a CSV (input and output tokens on separate rows).

Calls counted (LLM calls made inside tools are not saved and not counted):
- planner, query analysis: prompt from the question's log ("Input data of `analyze_query()`");
  reply rebuilt from the saved analysis text and the saved raw abstraction fields;
- planner, next step: saved prompt and reply (steps forced from a stored tree make no call);
- verifier: saved prompt and reply;
- executor: saved prompt and reply (command generation);
- planner, final answer: prompt rebuilt from its template, the question, the query analysis and the
  memory; saved reply.

Input tokens are the chat template applied to the engine's system prompt and the user prompt, as the
server received them (thinking off). Output tokens:
- free-text replies, saved as the model wrote them (final answers; every reply on the baseline
  branches, whose engine ignores response_format): the text plus the end-of-turn token, or exactly
  the limit if the text reaches it;
- structured replies saved in parsed form (str() of the Pydantic object, IR branches): rebuilt as
  JSON in schema order, so whitespace may differ from what the model wrote by a few tokens per reply;
- JSON replies cut off at the output limit (they fail to parse at their end): exactly the limit.
The CSV also counts the replies of each kind, and prompts that were missing.

This is the data step of analysis/input_tokens.py and analysis/output_tokens.py, which read its CSVs
(analysis/run_analysis.sh runs it). Run with a Python that has transformers and jinja2 (the analysis
environment) and the model's tokenizer in HF_HOME:
    python analysis/lib/count_tokens.py <label> --test-dir <root>/<plandb|baseline>/test --out <file.csv>
for example <label> ir_reuse_local_qwen38_t0_fp0_mt8192 with --test-dir <root>/plandb/test (C0 and the 12
reuse runs), and baseline_local_qwen38_t0_fp0_mt8192 with --test-dir <root>/baseline/test. The default tokenizer is
Qwen/Qwen3.8-27B, the model of every agent.
Without the tokenizer, --chars-per-token K gives a rough estimate instead (characters / K).
"""

import argparse
import ast
import io
import json
import math
import re
import os
import sys
import tokenize
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "plandb", "test", "run_stats"))
from runs import ALL, TEST_DIR, find_runs, outputs, question_log, write_csv  # noqa: E402

SYSTEM_PROMPT = "You are a helpful, creative, and smart assistant."  # ChatVLLM.DEFAULT_SYSTEM_PROMPT
EXECUTOR_MAX_TOKENS = 2048  # the executor calls the engine without max_tokens: the engine default

CALLS = ["planner: query analysis", "planner: next step", "planner: final answer", "verifier", "executor"]

# Reply fields in schema order, as str() of the Pydantic objects writes them.
FIELDS = {
    "planner: next step": ["justification", "context", "sub_goal", "tool_name", "abstract_goal"],
    "verifier": ["analysis", "output_values", "stop_signal"],
    "executor": ["analysis", "explanation", "command"],
}

FINAL_TEMPLATE = """
Task: Generate a concise final answer to the query based on all provided context.

Context:
- **Query:** {question}
- **Initial Analysis:** {analysis}
- **Actions Taken:** {actions}

Instructions:
1. Review the query and the results from all actions.
2. Synthesize the key findings into a clear, step-by-step summary of the process.
3. Provide a direct, precise answer to the original query.

Output Structure:
1.  **Process Summary:** A clear, step-by-step breakdown of how the query was addressed, including the purpose and key results of each action.
2.  **Answer:** A direct and concise final answer to the query.
"""

ANALYSIS_RE = re.compile(r"Concise Summary: (.*?)\n\nRequired Skills:\n(.*?)\n\nRelevant Tools:\n(.*?)"
                         r"\n\nAdditional Considerations:\n(.*)", re.S)


class Counter:
    def __init__(self, tokenizer_name, chars_per_token):
        self.cpt = chars_per_token
        if chars_per_token:
            self.tok = None
            self.method = f"estimate: characters / {chars_per_token}"
        else:
            from transformers import AutoTokenizer
            self.tok = AutoTokenizer.from_pretrained(tokenizer_name)
            self.method = f"tokenizer {tokenizer_name}, chat template, thinking off"

    def prompt(self, user):
        if self.tok is None:
            return math.ceil((len(SYSTEM_PROMPT) + len(user)) / self.cpt)
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]
        ids = self.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, enable_thinking=False)
        if isinstance(ids, dict) or hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        return len(ids)

    def reply(self, text, limit, finished=True):
        n = math.ceil(len(text) / self.cpt) if self.tok is None else len(self.tok.encode(text, add_special_tokens=False))
        return min(n + (1 if finished else 0), limit)


def parse_str_model(s, fields):
    """{field: value} from str() of a Pydantic model ('a=... b=...'), or None if s is not one."""
    if not s.startswith(fields[0] + "=") or "\n" in s:
        return None
    starts = []
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(s).readline))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    depth = 0
    for i, t in enumerate(tokens):
        if t.type == tokenize.OP and t.string in "([{":
            depth += 1
        elif t.type == tokenize.OP and t.string in ")]}":
            depth -= 1
        elif (depth == 0 and t.type == tokenize.NAME and t.string in fields and i + 1 < len(tokens)
              and tokens[i + 1].string == "="):
            starts.append((t.string, t.start[1], tokens[i + 1].end[1]))
    if not starts or starts[0][1] != 0:
        return None
    values = {}
    for k, (name, _, value_start) in enumerate(starts):
        end = starts[k + 1][1] if k + 1 < len(starts) else len(s)
        try:
            values[name] = ast.literal_eval(s[value_start:end].strip())
        except (ValueError, SyntaxError):
            return None
    return values


def is_cut_off(text):
    """JSON that fails to parse only at its end (or inside a string that never closes): the reply ran
    into the output limit. In the 2026-10 runs every unparseable JSON reply was of this kind."""
    t = text.strip()
    if not (t.startswith("{") or t.startswith("```")):
        return False
    body = t.strip("`").removeprefix("json").strip()
    try:
        json.loads(body)
        return False
    except json.JSONDecodeError as e:
        return e.pos >= len(body.rstrip()) - 1 or "Unterminated string" in e.msg


def text_reply(counter, text, limit, stats):
    """Output tokens of a reply saved as the model wrote it."""
    n = counter.reply(text, 10 ** 9, finished=False)
    if n >= limit:
        stats["replies cut off at the output limit"] += 1
        return limit
    stats["free-text replies (counted as written)"] += 1
    return n + 1


def structured_reply(counter, saved, fields, limit, stats):
    """Output tokens of a structured reply saved with str()."""
    if saved is None:
        return None
    s = str(saved)
    parsed = parse_str_model(s, fields)
    if parsed is not None:
        stats["replies rebuilt as JSON"] += 1
        obj = {k: v for k, v in parsed.items() if v is not None or k not in ("abstract_goal", "output_values")}
        return counter.reply(json.dumps(obj, ensure_ascii=False), limit)
    if is_cut_off(s):
        stats["replies cut off at the output limit"] += 1
        return limit
    return text_reply(counter, s, limit, stats)


def split_analysis(saved):
    """(text of the analysis as str() wrote it, its fields or None): the saved text minus the
    rendered normalized tools that were appended to it."""
    text = saved
    marker = text.rfind("\n\nNormalized Tools:\n")
    if marker >= 0:
        text = text[:marker]
    m = ANALYSIS_RE.fullmatch(text.strip())
    if not m:
        return text, None
    summary, skills, tools, considerations = m.groups()
    as_str = (f"\nConcise Summary: {summary}\n\nRequired Skills:\n{skills}\n\nRelevant Tools:\n{tools}"
              f"\n\nAdditional Considerations:\n{considerations}\n")
    return as_str, {"concise_summary": summary, "required_skills": skills, "relevant_tools": tools,
                    "additional_considerations": considerations}


def analysis_prompt(log):
    if not log:
        return None
    for line in log.splitlines():
        if line.startswith("Input data of `analyze_query()`:"):
            try:
                content = ast.literal_eval(line.split(":", 1)[1].strip())
            except (ValueError, SyntaxError):
                return None
            return "\n".join(c for c in content if isinstance(c, str))
    return None


def question_tokens(counter, d, log, limit, stats):
    """{call: [(input tokens, output tokens), ...]} for one question."""
    calls = defaultdict(list)
    steps = d.get("step_count") or 0
    analysis_text, analysis_fields = split_analysis(d.get("query_analysis") or "") if "query_analysis" in d else (None, None)

    if "query_analysis" in d:
        prompt = analysis_prompt(log)
        if prompt is None:
            stats["prompts missing (query analysis: no log)"] += 1
        if analysis_fields is not None and "query_abstraction" in d:  # parsed by the IR planner
            raw = (d.get("query_abstraction") or {}).get("raw") or {}
            obj = {k: analysis_fields[k] for k in ("concise_summary", "required_skills", "relevant_tools")}
            if "normalized_tools" in raw:
                obj["normalized_tools"] = raw["normalized_tools"]
            obj["additional_considerations"] = analysis_fields["additional_considerations"]
            for k in ("abstract_query", "initial_bindings"):
                if k in raw:
                    obj[k] = raw[k]
            stats["replies rebuilt as JSON"] += 1
            out = counter.reply(json.dumps(obj, ensure_ascii=False), limit)
        elif is_cut_off(analysis_text):
            stats["replies cut off at the output limit"] += 1
            out = limit
        else:
            out = text_reply(counter, analysis_text, limit, stats)
        calls["planner: query analysis"].append((counter.prompt(prompt) if prompt is not None else None, out))

    for s in range(1, steps + 1):
        prompt = d.get(f"action_predictor_{s}_prompt")
        if prompt:
            out = structured_reply(counter, d.get(f"action_predictor_{s}_response"), FIELDS["planner: next step"], limit, stats)
            calls["planner: next step"].append((counter.prompt(prompt), out))
        prompt = d.get(f"verifier_{s}_prompt")
        if prompt:
            text = "\n".join(p for p in prompt if isinstance(p, str)) if isinstance(prompt, list) else prompt
            out = structured_reply(counter, d.get(f"verifier_{s}_response"), FIELDS["verifier"], limit, stats)
            calls["verifier"].append((counter.prompt(text), out))
        prompt = d.get(f"tool_commander_{s}_prompt")
        if prompt:
            out = structured_reply(counter, d.get(f"tool_commander_{s}_response"), FIELDS["executor"], EXECUTOR_MAX_TOKENS, stats)
            calls["executor"].append((counter.prompt(prompt), out))

    for key in ("direct_output", "final_output"):
        if key in d and d[key] is not None:
            analysis = analysis_text if analysis_text is not None else ""
            prompt = FINAL_TEMPLATE.format(question=d.get("query", ""), analysis=analysis,
                                           actions=repr(d.get("memory") or {}))
            out = text_reply(counter, str(d[key]), limit, stats)
            calls["planner: final answer"].append((counter.prompt(prompt), out))
    return calls


def main():
    parser = argparse.ArgumentParser(description="Compare input and output tokens per agent across the runs of a label.")
    parser.add_argument("label", help="e.g. ir_reuse_local_qwen38_t0_fp0_mt8192")
    parser.add_argument("--test-dir", default=TEST_DIR, help="folder holding <benchmark>/results and logs (default: plandb/test)")
    parser.add_argument("--benchmarks", nargs="*", help="only these benchmarks (default: every benchmark with a run)")
    parser.add_argument("--tokenizer", default="Qwen/Qwen3.8-27B", help="tokenizer name or path (found through HF_HOME)")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="output limit of planner, verifier and final answer (default: from _mt<n> in the label)")
    parser.add_argument("--chars-per-token", type=float, default=None,
                        help="no tokenizer: estimate tokens as characters / this number")
    parser.add_argument("--out", default=None, help="CSV file (default: <label>_tokens.csv)")
    args = parser.parse_args()

    limit = args.max_tokens
    if limit is None:
        m = re.search(r"_mt(\d+)", args.label)
        if not m:
            raise SystemExit("Give --max-tokens: the label has no _mt<n>.")
        limit = int(m.group(1))
    runs, benchmarks = find_runs(args.label, args.test_dir, args.benchmarks)
    if not runs:
        raise SystemExit(f"No results folder named {args.label} or {args.label}_* under {args.test_dir}/*/results")
    counter = Counter(args.tokenizer, args.chars_per_token)

    questions = defaultdict(lambda: defaultdict(int))
    sums = defaultdict(lambda: defaultdict(float))     # (benchmark, call, direction, "total"|"calls") -> run
    quality = defaultdict(lambda: defaultdict(int))    # (benchmark, item) -> run
    for run in runs:
        for task in benchmarks:
            for index, d in outputs(args.test_dir, task, run):
                stats = defaultdict(int)
                calls = question_tokens(counter, d, question_log(args.test_dir, task, run, index), limit, stats)
                for b in (task, ALL):
                    questions[b][run] += 1
                    for item, n in stats.items():
                        quality[(b, item)][run] += n
                    for call, pairs in calls.items():
                        for name in (call, "all calls"):
                            sums[(b, name, "calls")][run] += len(pairs)
                            for direction, i in (("input", 0), ("output", 1)):
                                known = [p[i] for p in pairs if p[i] is not None]
                                sums[(b, name, direction, "total")][run] += sum(known)
                                sums[(b, name, direction, "counted")][run] += len(known)

    rows = [((ALL, "method", "", counter.method), {r: "" for r in runs})]
    for b in [ALL] + benchmarks:
        have = [r for r in runs if questions[b].get(r)]
        rows.append(((b, "questions", "", "count"), {r: questions[b][r] for r in have}))
        for call in CALLS + ["all calls"]:
            rows.append(((b, call, "", "calls"), {r: int(sums[(b, call, "calls")][r]) for r in have}))
            for direction in ("input", "output"):
                total = {r: int(sums[(b, call, direction, "total")][r]) for r in have}
                counted = {r: sums[(b, call, direction, "counted")][r] for r in have}
                rows.append(((b, call, direction, "total tokens"), total))
                rows.append(((b, call, direction, "mean tokens per question"), {r: total[r] / questions[b][r] for r in have}))
                rows.append(((b, call, direction, "mean tokens per call"),
                             {r: (total[r] / counted[r] if counted[r] else None) for r in have}))
        for item in ("replies rebuilt as JSON", "replies cut off at the output limit",
                     "free-text replies (counted as written)", "prompts missing (query analysis: no log)"):
            rows.append(((b, item, "", "count"), {r: quality[(b, item)].get(r, 0) for r in have}))
    out = args.out or f"{args.label}_tokens.csv"
    write_csv(out, ["benchmark", "calls", "tokens", "statistic"], rows, runs)
    print(f"{len(runs)} run(s): {', '.join(runs)}\nbenchmarks: {', '.join(benchmarks)}\n{counter.method}\nwrote {out}")


if __name__ == "__main__":
    main()
