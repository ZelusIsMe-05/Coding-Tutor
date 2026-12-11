#!/usr/bin/env python3
"""Post-test: after a dialogue, the student writes the target function and the unit tests decide
Pass or Fail. This is the outcome that labels the dialogue for the verifier.

For the generated tasks (datagen/), this replaces the chain
  make_prompt.py --student_posttest -> LM_inference.py -> process_completion.py -> parser/pass_k.py
- the student model is called through an OpenAI-compatible endpoint, nothing is loaded here;
- the function body is extracted with Python's own parser instead of tree-sitter;
- the tests of the task's mini-repo run in a temporary copy, on Linux or Windows.
The prompts are the repository's own (prompt_student_posttest, student_posttest_<level> templates).

--rounds final  one post-test per dialogue, after its last round. This is all the verifier labels
                use (the final outcome), so it is the cheap choice for the data-collection run.
                Output: <output_dir>/<level>/final/
--rounds all    one post-test after every round, as run_code_gen.sh does; needed for per-round
                metrics (TOR) when comparing tutors. Output: <output_dir>/<level>/round_<r>/

Each output folder gets completion_lm.jsonl (raw answers), completion.jsonl (one extracted body per
line, with idx) and test_results.jsonl (the same lines plus "Result": "Pass" or "Fail"), the formats
of the original scripts. Every step resumes: running the command again only does what is missing.

Note: the tests execute model-written code. Run this on Kaggle/Colab or another disposable machine.

Example (from the Coding-Tutor folder):
  python freerun/posttest.py --student_model llama3.1:8b --endpoint http://localhost:11434/v1 \
      --dialogue_dir output/dialogue/vanilla/qwen2.5-7b-instruct \
      --output_dir output/student_posttest/vanilla/qwen2.5-7b-instruct
"""

import argparse
import ast
import copy
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "traver"))
os.chdir(ROOT)  # the prompt templates are opened with paths relative to the repo root

import tiktoken  # noqa: E402
from openai import OpenAI, APIConnectionError, APITimeoutError, RateLimitError, InternalServerError  # noqa: E402
from chatarena.backends.openai_vllm import _clean  # noqa: E402
from utils.make_prompt import prompt_student_posttest  # noqa: E402

LEVELS = ["low_level", "med_level", "high_level"]
WRONG_CODE = "    pass\n"  # what process_completion.py writes when no function body is found
K_LIST = [1, 3, 5, 10]


# ---------------------------------------------------------------- files

def read_jsonl(path):
    rows = []
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- prompts

def build_jobs(dialogues, elements, level, rounds, max_round, tokenizer, args):
    """[(folder, [(namespace, prompt), ...]), ...] for one student level."""
    def prompt(conv, d):
        return prompt_student_posttest(copy.deepcopy(conv), d, tokenizer, level=level,
                                       max_cognitive_load=args.max_cognitive_load,
                                       max_code_context=args.max_code_context)

    usable = [(dial, elements[dial["namespace"]]) for dial in dialogues if dial["namespace"] in elements]
    if rounds == "final":
        items = []
        for dial, d in usable:
            conv = dial["conversation"]
            cut = (len(conv) // 2) * 2 or len(conv)  # last complete tutor-student round, as round_<max>
            items.append((dial["namespace"], prompt(conv[:cut], d)))
        return [("final", items)]
    jobs = []
    for r in range(1, max_round + 1):
        items = [(dial["namespace"], prompt(dial["conversation"][:2 * r], d))
                 for dial, d in usable if len(dial["conversation"]) >= 2 * r]
        if items:
            jobs.append((f"round_{r}", items))
    return jobs


# ---------------------------------------------------------------- generation

class Student:
    def __init__(self, args):
        self.client = OpenAI(api_key=args.api_key, base_url=args.endpoint)
        self.args = args

    def _create(self, prompt, n):
        a = self.args
        for attempt in range(6):
            try:
                return self.client.chat.completions.create(
                    model=a.student_model, messages=[{"role": "user", "content": prompt}],
                    temperature=a.temperature, top_p=a.top_p, max_tokens=a.max_tokens, n=n)
            except (APIConnectionError, APITimeoutError, RateLimitError, InternalServerError):
                if attempt == 5:
                    raise
                time.sleep(min(60, 2 ** attempt * 2))

    def sample(self, prompt):
        out = [_clean(c.message.content) for c in self._create(prompt, self.args.n).choices]
        missing = self.args.n - len(out)
        if missing > 0:  # servers that ignore `n` (Ollama, llama.cpp, ...): ask for the rest in parallel
            with ThreadPoolExecutor(max_workers=min(missing, 4)) as pool:
                extra = pool.map(lambda _: self._create(prompt, 1).choices[0].message.content, range(missing))
                out.extend(_clean(text) for text in extra)
        return out[:self.args.n]


def generate(student, items, out_file, workers, tag):
    done = {r["namespace"] for r in read_jsonl(out_file)}
    todo = [(ns, p) for ns, p in items if ns not in done]
    if not todo:
        return 0
    print(f"{tag}: generating {len(todo)} x {student.args.n} completions", flush=True)
    lock, failed = threading.Lock(), 0
    with open(out_file, "a", encoding="utf-8") as fw, ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(student.sample, p): ns for ns, p in todo}
        for fut in as_completed(futures):
            ns = futures[fut]
            try:
                completions = fut.result()
            except Exception as e:
                failed += 1
                print(f"{tag}: FAILED {ns}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                continue
            with lock:
                fw.write(json.dumps({"namespace": ns, "completion": completions}, ensure_ascii=False) + "\n")
                fw.flush()
    return failed


# ---------------------------------------------------------------- body extraction

def _indent(line):
    return len(line) - len(line.lstrip())


def code_from_response(text):
    """The first markdown code block, or the whole answer if there is none (as in process_completion.py)."""
    lines = text.split("\n")
    start = end = None
    for i, line in enumerate(lines):
        if line.strip().startswith("```"):
            if start is None:
                start = i + 1
            else:
                end = i
                break
    if start is None:
        start, end = 0, len(lines)
    elif end is None:
        end = len(lines)
    return "\n".join(lines[start:end])


def _imports_outside(tree, func, lines):
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)) and not (func.lineno <= node.lineno <= func.end_lineno):
            out.append(textwrap.dedent("\n".join(lines[node.lineno - 1:node.end_lineno])))
    return out


def _find_def(node, name):
    for child in ast.iter_child_nodes(node):  # depth-first, in source order
        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) and child.name == name:
            return child
        found = _find_def(child, name)
        if found:
            return found
    return None


def _body_with_ast(code, name):
    tree = ast.parse(code)
    func = _find_def(tree, name)
    if func is None:
        return None
    lines = code.split("\n")
    stmts = func.body
    first = stmts[0]
    if isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant) \
            and isinstance(first.value.value, str):
        stmts = stmts[1:]  # drop the docstring
    if not stmts:
        return None
    if stmts[0].lineno == func.lineno:  # one-line body: def f(x): return x
        pad = " " * (func.col_offset + 4)
        body = [pad + (ast.get_source_segment(code, s) or "") for s in stmts]
    else:
        body = lines[stmts[0].lineno - 1:func.end_lineno]
    pad = " " * _indent(next(ln for ln in body if ln.strip()))
    imports = [textwrap.indent(imp, pad) for imp in _imports_outside(tree, func, lines)]
    return "\n".join(imports + body)


def _body_by_indent(code, name):
    """Fallback for answers that do not parse (cut off, '...' placeholders): use indentation only."""
    lines = code.split("\n")
    pat = re.compile(r"^(\s*)(async\s+)?def\s+%s\s*\(" % re.escape(name))
    for i, line in enumerate(lines):
        m = pat.match(line)
        if not m:
            continue
        def_indent = len(m.group(1))
        j, depth = i, 0
        while j < len(lines):  # end of the signature: parentheses closed and a trailing ':'
            depth += lines[j].count("(") - lines[j].count(")")
            if depth <= 0 and lines[j].split("#")[0].rstrip().endswith(":"):
                break
            j += 1
        body = []
        for ln in lines[j + 1:]:
            if ln.strip() and _indent(ln) <= def_indent:
                break
            body.append(ln)
        while body and not body[-1].strip():
            body.pop()
        k = next((x for x, ln in enumerate(body) if ln.strip()), None)
        if k is None:
            return None
        s = body[k].strip()
        q = re.match(r"^[rRuUbB]?('''|\"\"\")", s)
        if q:  # skip the docstring
            quote = q.group(1)
            if s.count(quote) >= 2:
                body = body[k + 1:]
            else:
                end = next((x for x in range(k + 1, len(body)) if quote in body[x]), len(body) - 1)
                body = body[end + 1:]
        if not any(ln.strip() for ln in body):
            return None
        pad = " " * _indent(next(ln for ln in body if ln.strip()))
        imports = [pad + ln.strip() for x, ln in enumerate(lines)
                   if re.match(r"^\s*(import\s|from\s+\S+\s+import\s)", ln) and not (i <= x <= j + len(body))]
        return "\n".join(imports + body)
    return None


def extract_body(text, name):
    """Function body of `name` in a model answer, following process_completion.extract_body_gpt."""
    code = code_from_response(text)
    if f"def {name}(" not in code:
        # the answer is a bare body: keep the lines indented at least as much as the first one
        lines = code.strip("\n").split("\n")
        if not lines or not lines[0].strip():
            return WRONG_CODE
        first = _indent(lines[0])
        out = []
        for line in lines:
            if line.strip() == "" or _indent(line) >= first:
                out.append(line)
            else:
                break
        return "\n".join(out)
    try:
        body = _body_with_ast(code, name)
    except Exception:  # SyntaxError and friends: the answer does not parse
        body = _body_by_indent(code, name)
    return body if body else WRONG_CODE


def extract(lm_file, out_file):
    rows, idx = [], 0
    for r in read_jsonl(lm_file):
        name = r["namespace"].split(".")[-1]
        completions = r["completion"] if isinstance(r["completion"], list) else [r["completion"]]
        for c in completions:
            rows.append({"namespace": r["namespace"], "completion": extract_body(c, name), "idx": idx})
            idx += 1
    write_jsonl(out_file, rows)
    return rows


# ---------------------------------------------------------------- tests

def run_tests(meta, body, tasks_dir, timeout):
    """Put `body` in place of the target's body (as pass_k.SetUp_evaluation does) and run the task's tests."""
    if body == WRONG_CODE:
        return "Fail"
    task_id, rel_path = meta["completion_path"].split("/repo/", 1)
    src = Path(tasks_dir) / task_id / "repo"
    with tempfile.TemporaryDirectory(prefix="posttest_") as tmp:
        repo = Path(tmp) / "repo"
        shutil.copytree(src, repo, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        target = repo / rel_path
        lines = target.read_text(encoding="utf-8").splitlines(keepends=True)
        sos, eos = meta["body_position"][0] - 1, meta["body_position"][1]
        code = textwrap.indent(textwrap.dedent(body), " " * meta["indent"])
        target.write_text("".join(lines[:sos] + ["\n", code, "\n"] + lines[eos:]), encoding="utf-8")
        env = dict(os.environ, PYTHONHASHSEED="0", PYTHONDONTWRITEBYTECODE="1")
        cmd = [sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", *meta["tests"]]
        try:
            proc = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=timeout, env=env)
        except subprocess.TimeoutExpired:
            return "Fail"
        return "Pass" if proc.returncode == 0 else "Fail"


def test_all(rows, metadata, tasks_dir, log_file, workers, timeout, tag):
    done = {(r["namespace"], r["completion"]): r["Result"] for r in read_jsonl(log_file)}
    todo, seen = [], set(done)
    for r in rows:
        key = (r["namespace"], r["completion"])
        if key not in seen and r["namespace"] in metadata:
            todo.append(r)
            seen.add(key)
    if todo:
        print(f"{tag}: testing {len(todo)} distinct completions", flush=True)
        lock = threading.Lock()
        with open(log_file, "a", encoding="utf-8") as fw, ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(run_tests, metadata[r["namespace"]], r["completion"], tasks_dir, timeout): r
                       for r in todo}
            for fut in as_completed(futures):
                r = futures[fut]
                try:
                    result = fut.result()
                except Exception as e:  # broken task folder etc.: count as a failure of the completion
                    print(f"{tag}: test error {r['namespace']}: {e}", file=sys.stderr, flush=True)
                    result = "Fail"
                done[(r["namespace"], r["completion"])] = result
                with lock:
                    fw.write(json.dumps(dict(r, Result=result), ensure_ascii=False) + "\n")
                    fw.flush()
    # one result per completion line (identical completions share their result)
    return [dict(r, Result=done.get((r["namespace"], r["completion"]), "Fail")) for r in rows]


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def summarize(results):
    per_ns = {}
    for r in results:
        n, c = per_ns.get(r["namespace"], (0, 0))
        per_ns[r["namespace"]] = (n + 1, c + (r["Result"] == "Pass"))
    if not per_ns:
        return {}
    out = {"dialogues": len(per_ns),
           "label_1_rate": sum(c > 0 for n, c in per_ns.values()) / len(per_ns)}
    n_min = min(n for n, c in per_ns.values())
    for k in K_LIST:
        if k <= n_min:
            out[f"pass@{k}"] = sum(pass_at_k(n, c, k) for n, c in per_ns.values()) / len(per_ns)
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt_element_file", default="datagen/out/prompt_elements_gen.jsonl")
    ap.add_argument("--metadata_file", default="datagen/out/metadata_gen.jsonl")
    ap.add_argument("--tasks_dir", default="datagen/tasks")
    ap.add_argument("--dialogue_dir", required=True, help="output/dialogue/<setting>/<tutor_label>")
    ap.add_argument("--output_dir", required=True, help="output/student_posttest/<setting>/<tutor_label>")
    ap.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS)
    ap.add_argument("--rounds", default="final", choices=["final", "all"])
    ap.add_argument("--student_model", default=None, help="required unless --skip_generation")
    ap.add_argument("--endpoint", default="http://localhost:11434/v1")
    ap.add_argument("--api_key", default=os.environ.get("OPENAI_API_KEY", "EMPTY"))
    ap.add_argument("--n", type=int, default=10, help="completions per post-test (run_code_gen.sh uses 10)")
    ap.add_argument("--temperature", type=float, default=0.4)
    ap.add_argument("--top_p", type=float, default=0.95)
    # LM_inference.py used 500, but chat models often copy the code context (up to --max_code_context
    # tokens) and the docstring before the body: with 500 the answer was cut before the body was written.
    ap.add_argument("--max_tokens", type=int, default=2048)
    ap.add_argument("--max_interaction_round", type=int, default=8)
    ap.add_argument("--max_cognitive_load", type=int, default=60)
    ap.add_argument("--max_code_context", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=8, help="post-tests generated at the same time")
    ap.add_argument("--test_workers", type=int, default=max(1, (os.cpu_count() or 2)))
    ap.add_argument("--test_timeout", type=int, default=30, help="seconds per completion")
    ap.add_argument("--skip_generation", action="store_true", help="only extract and test existing answers")
    args = ap.parse_args()
    if not args.skip_generation and not args.student_model:
        ap.error("--student_model is required (or use --skip_generation)")

    elements = {d["namespace"]: d for d in read_jsonl(args.prompt_element_file)}
    metadata = {d["namespace"]: d for d in read_jsonl(args.metadata_file)}
    tokenizer = tiktoken.encoding_for_model("gpt-4")
    student = None if args.skip_generation else Student(args)
    failed = 0
    report = {}
    for level in args.levels:
        dial_file = Path(args.dialogue_dir) / level / "simulated_dialogs.jsonl"
        dialogues = read_jsonl(dial_file)
        if not dialogues:
            print(f"[{level}] no dialogues in {dial_file}, skipped", flush=True)
            continue
        jobs = build_jobs(dialogues, elements, level, args.rounds, args.max_interaction_round, tokenizer, args)
        for folder, items in jobs:
            tag = f"[{level}/{folder}]"
            out = Path(args.output_dir) / level / folder
            out.mkdir(parents=True, exist_ok=True)
            write_jsonl(out / "prompt.jsonl", [{"namespace": ns, "prompt": p} for ns, p in items])
            if student:
                failed += generate(student, items, out / "completion_lm.jsonl", args.workers, tag)
            rows = extract(out / "completion_lm.jsonl", out / "completion.jsonl")
            results = test_all(rows, metadata, args.tasks_dir, out / "test_results.jsonl",
                               args.test_workers, args.test_timeout, tag)
            summary = summarize(results)
            report[f"{level}/{folder}"] = summary
            print(f"{tag} " + "  ".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}"
                                         for k, v in summary.items()), flush=True)
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(args.output_dir) / "summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    if failed:
        print(f"{failed} post-tests failed to generate; run the same command again to retry them.", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
