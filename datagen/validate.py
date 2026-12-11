#!/usr/bin/env python3
"""Validate generated coding-tutoring tasks and build the dataset files.

Usage (run from the Coding-Tutor folder):
  python datagen/validate.py check <task_id> [<task_id> ...]
  python datagen/validate.py check-all
  python datagen/validate.py build

Options:
  --tasks-dir DIR   folder that holds one sub-folder per task (default: datagen/tasks)
  --out-dir DIR     where `build` writes its files (default: datagen/out)

A task passes `check` when:
  * meta.json is complete and the namespace matches the code;
  * every declared dependency exists, has the declared type (intra-class /
    intra-file / cross-file) and is used by the target function, and the
    target uses no undeclared repository dependency;
  * the reference implementation passes every test (twice, with two hash seeds);
  * a stub (`raise NotImplementedError`) fails the tests;
  * the naive_solution (what a student without repository knowledge would
    write) fails the tests;
  * the code imports only the standard library and the task's own packages.
"""

import argparse
import ast
import csv
import datetime
import difflib
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_TASKS_DIR = HERE / "tasks"
DEFAULT_OUT_DIR = HERE / "out"
SEEDS_FILE = HERE / "seeds.jsonl"
VALIDATION_FILE = "_validation.json"

DEP_TYPES = ("intra_class", "intra_file", "cross_file")
DEP_HEADERS = {
    "intra_class": "# Intra-class Dependency:\n",
    "intra_file": "# Intra-file Dependency:\n",
    "cross_file": "# Cross-file Dependency:\n",
}
REQUIRED_META = ("task_id", "namespace", "type", "class_name", "function_name",
                 "completion_path", "dependencies", "reference_steps", "tests",
                 "naive_solution")
FORBIDDEN_MODULES = {"subprocess", "socket", "requests", "urllib", "http", "ftplib",
                     "smtplib", "telnetlib", "ctypes", "multiprocessing", "shutil",
                     "webbrowser", "ssl", "selectors", "signal"}
FORBIDDEN_CALLS = {"os.system", "os.popen", "os.remove", "os.unlink", "os.rmdir",
                   "os.removedirs", "os.kill", "os.fork", "os.execv", "os.execl",
                   "os.spawnl", "os.spawnv", "eval", "exec", "compile", "__import__"}
TEST_TIMEOUT_S = 120
DUPLICATE_RATIO = 0.85


# --------------------------------------------------------------------------- helpers

def _read(path):
    return Path(path).read_text(encoding="utf-8")


def _dotted(rel_path):
    parts = list(Path(rel_path).with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _fingerprint(task_dir):
    h = hashlib.sha256()
    for p in sorted(Path(task_dir).rglob("*")):
        if p.is_dir() or "__pycache__" in p.parts or p.name == VALIDATION_FILE:
            continue
        h.update(str(p.relative_to(task_dir)).replace("\\", "/").encode())
        h.update(p.read_bytes())
    return h.hexdigest()


def _stdlib_names():
    return set(getattr(sys, "stdlib_module_names", ())) | set(sys.builtin_module_names)


def _call_name(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return None


def _docstring_node(fn):
    if fn.body and isinstance(fn.body[0], ast.Expr) and isinstance(getattr(fn.body[0], "value", None), ast.Constant) \
            and isinstance(fn.body[0].value.value, str):
        return fn.body[0]
    return None


def _header_lines(lines, node):
    """Source lines of a def/class header plus its docstring (EvoCodeBench dependency format)."""
    doc = _docstring_node(node) if hasattr(node, "body") else None
    if doc is not None:
        end = doc.end_lineno
    elif getattr(node, "body", None):
        end = node.body[0].lineno - 1
    else:
        end = node.lineno
    end = max(end, node.lineno)
    return textwrap.dedent("\n".join(lines[node.lineno - 1:end])).rstrip("\n").split("\n")


# --------------------------------------------------------------------------- repository model

class Repo:
    def __init__(self, repo_dir):
        self.dir = Path(repo_dir)
        self.modules = {}  # dotted -> (rel_path, source, lines, tree)
        for p in sorted(self.dir.rglob("*.py")):
            rel = p.relative_to(self.dir)
            if rel.parts[0] == "tests" or "__pycache__" in rel.parts:
                continue
            src = _read(p)
            tree = ast.parse(src, filename=str(rel))
            self.modules[_dotted(rel)] = (rel.as_posix(), src, src.split("\n"), tree)
        self.local_roots = {d.split(".")[0] for d in self.modules if d}

    def split_namespace(self, namespace):
        parts = namespace.split(".")
        for i in range(len(parts), 0, -1):
            mod = ".".join(parts[:i])
            if mod in self.modules:
                return mod, parts[i:]
        return None, parts

    def class_members(self, cls):
        members = {}
        for item in cls.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                members.setdefault(item.name, ("method", item))
            elif isinstance(item, ast.Assign):
                for t in item.targets:
                    if isinstance(t, ast.Name):
                        members.setdefault(t.id, ("attribute", item))
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                members.setdefault(item.target.id, ("attribute", item))
        for fn in cls.body:
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                targets = []
                if isinstance(node, ast.Assign):
                    targets = node.targets
                elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
                    targets = [node.target]
                for t in targets:
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Attribute) and isinstance(sub.value, ast.Name) \
                                and sub.value.id == "self":
                            members.setdefault(sub.attr, ("attribute", node))
        return members

    def top_level(self, tree):
        names = {}
        for item in tree.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names[item.name] = ("callable" if not isinstance(item, ast.ClassDef) else "class", item)
            elif isinstance(item, ast.Assign):
                for t in item.targets:
                    if isinstance(t, ast.Name):
                        names.setdefault(t.id, ("variable", item))
            elif isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                names.setdefault(item.target.id, ("variable", item))
        return names

    def resolve(self, namespace):
        """Return dict(module, cls, name, kind, node) or None."""
        mod, rest = self.split_namespace(namespace)
        if mod is None or not rest or len(rest) > 2:
            return None
        _, _, _, tree = self.modules[mod]
        top = self.top_level(tree)
        if len(rest) == 1:
            if rest[0] not in top:
                return None
            kind, node = top[rest[0]]
            return {"module": mod, "cls": None, "name": rest[0], "kind": kind, "node": node}
        cls_name, member = rest
        if cls_name not in top or top[cls_name][0] != "class":
            return None
        members = self.class_members(top[cls_name][1])
        if member not in members:
            return None
        kind, node = members[member]
        return {"module": mod, "cls": cls_name, "name": member, "kind": kind, "node": node}

    def dependency_entry(self, namespace, info):
        lines = self.modules[info["module"]][2]
        if info["kind"] in ("method", "callable", "class") and hasattr(info["node"], "body"):
            body = "".join("    " + ln + "\n" for ln in _header_lines(lines, info["node"]))
            return f"{namespace}\n{body}\n"
        return f"{namespace}\n\n"


# --------------------------------------------------------------------------- test running

def _run_pytest(repo_dir, hash_seed="0"):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONHASHSEED=hash_seed, PYTHONUTF8="1")
    env.pop("PYTHONPATH", None)
    cmd = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"]
    try:
        proc = subprocess.run(cmd, cwd=repo_dir, env=env, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=TEST_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return -1, f"timed out after {TEST_TIMEOUT_S}s"
    out = (proc.stdout + proc.stderr).strip().splitlines()
    return proc.returncode, "\n".join(out[-25:])


def _with_mutated_target(repo_dir, completion_path, new_lines, fn):
    tmp = Path(tempfile.mkdtemp(prefix="datagen_"))
    try:
        dst = tmp / "repo"
        shutil.copytree(repo_dir, dst, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
        if new_lines is not None:
            (dst / completion_path).write_text("\n".join(new_lines), encoding="utf-8")
        return fn(dst)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _pytest_available():
    proc = subprocess.run([sys.executable, "-m", "pytest", "--version"], capture_output=True, text=True)
    return proc.returncode == 0


# --------------------------------------------------------------------------- check one task

def check_task(task_dir, run_tests=True):
    task_dir = Path(task_dir)
    errors, warnings = [], []
    record = {}
    meta_path = task_dir / "meta.json"
    repo_dir = task_dir / "repo"
    if not meta_path.exists():
        return {"status": "fail", "errors": ["meta.json is missing"], "warnings": []}, None
    try:
        meta = json.loads(_read(meta_path))
    except json.JSONDecodeError as e:
        return {"status": "fail", "errors": [f"meta.json is not valid JSON: {e}"], "warnings": []}, None

    for key in REQUIRED_META:
        if key not in meta:
            errors.append(f"meta.json lacks the key '{key}'")
    if errors:
        return {"status": "fail", "errors": errors, "warnings": []}, None
    if meta["task_id"] != task_dir.name:
        errors.append(f"meta.task_id '{meta['task_id']}' differs from the folder name '{task_dir.name}'")
    if meta["type"] not in ("method", "function"):
        errors.append("meta.type must be 'method' or 'function'")
    if meta["type"] == "function" and meta["class_name"]:
        errors.append("a 'function' task must have class_name null")
    if meta["type"] == "method" and not meta["class_name"]:
        errors.append("a 'method' task needs class_name")
    deps = meta["dependencies"]
    if not isinstance(deps, dict) or set(deps) - set(DEP_TYPES):
        errors.append(f"meta.dependencies must be an object with keys {DEP_TYPES}")
        return {"status": "fail", "errors": errors, "warnings": []}, None
    for t in DEP_TYPES:
        deps.setdefault(t, [])
    all_deps = [d for t in DEP_TYPES for d in deps[t]]
    if not all_deps:
        errors.append("the task declares no dependency")
    if len(set(all_deps)) != len(all_deps):
        errors.append("a dependency is declared twice")
    if meta["type"] == "function" and deps["intra_class"]:
        errors.append("a 'function' task cannot have intra_class dependencies")

    # ---- repository and target
    comp = repo_dir / meta["completion_path"]
    if not comp.exists():
        errors.append(f"completion_path '{meta['completion_path']}' does not exist under repo/")
        return {"status": "fail", "errors": errors, "warnings": warnings}, None
    if not (repo_dir / "tests").is_dir() or not list((repo_dir / "tests").glob("test_*.py")):
        errors.append("repo/tests/ has no test_*.py file")
    try:
        repo = Repo(repo_dir)
    except SyntaxError as e:
        errors.append(f"syntax error in repository code: {e}")
        return {"status": "fail", "errors": errors, "warnings": warnings}, None

    module = _dotted(Path(meta["completion_path"]))
    expected_ns = ".".join(x for x in (module, meta["class_name"], meta["function_name"]) if x)
    if meta["namespace"] != expected_ns:
        errors.append(f"namespace should be '{expected_ns}' (got '{meta['namespace']}')")
    _, _, lines, tree = repo.modules[module]
    target, target_cls = None, None
    for item in tree.body:
        if meta["class_name"] and isinstance(item, ast.ClassDef) and item.name == meta["class_name"]:
            target_cls = item
            for sub in item.body:
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)) and sub.name == meta["function_name"]:
                    target = sub
        elif not meta["class_name"] and isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and item.name == meta["function_name"]:
            target = item
    if target is None:
        errors.append(f"target '{meta['namespace']}' not found in {meta['completion_path']}")
        return {"status": "fail", "errors": errors, "warnings": warnings}, None

    doc_node = _docstring_node(target)
    if doc_node is None:
        errors.append("the target function has no docstring")
        return {"status": "fail", "errors": errors, "warnings": warnings}, None
    docstring = ast.get_docstring(target) or ""
    if ":param" not in docstring and len(target.args.args) > (1 if meta["class_name"] else 0):
        errors.append("the target docstring has no ':param' lines")
    if ":return" not in docstring:
        errors.append("the target docstring has no ':return' line")
    if "Input-Output Arguments" not in docstring:
        warnings.append("the target docstring lacks the 'Input-Output Arguments' header")
    if len(target.body) < 2:
        errors.append("the target function has no body besides its docstring")

    # ---- dependencies
    used_attrs, used_names = set(), set()
    for stmt in target.body[1:]:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Attribute):
                used_attrs.add((_call_name(node.value), node.attr))
            elif isinstance(node, ast.Name):
                used_names.add(node.id)
    attr_names = {a for _, a in used_attrs}
    for dep_type in DEP_TYPES:
        for ns in deps[dep_type]:
            info = repo.resolve(ns)
            if info is None:
                errors.append(f"dependency '{ns}' does not exist in the repository")
                continue
            same_module = info["module"] == module
            same_class = same_module and info["cls"] == meta["class_name"] and info["cls"] is not None
            actual = "intra_class" if same_class else ("intra_file" if same_module else "cross_file")
            if actual != dep_type:
                errors.append(f"dependency '{ns}' is {actual}, not {dep_type}")
            if info["name"] == meta["function_name"] and same_class:
                errors.append(f"dependency '{ns}' is the target itself")
            if dep_type == "intra_class":
                used = any(attr == info["name"] and base in ("self", "cls", meta["class_name"])
                           for base, attr in used_attrs)
            else:
                used = info["name"] in used_names or info["name"] in attr_names \
                    or (info["cls"] is not None and info["cls"] in used_names | attr_names)
            if not used:
                errors.append(f"dependency '{ns}' is declared but the target never uses it")
            if info["name"].startswith("_") and re.search(rf"(?<![\w]){re.escape(info['name'])}(?![\w])", docstring):
                errors.append(f"the target docstring reveals the private dependency name '{info['name']}'")

    # undeclared repository dependencies used by the target
    declared = set(all_deps)
    if target_cls is not None:
        for name, (kind, _node) in repo.class_members(target_cls).items():
            ns = f"{module}.{meta['class_name']}.{name}"
            if name == meta["function_name"] or ns in declared or (name.startswith("__") and name.endswith("__")):
                continue
            if any(attr == name and base in ("self", "cls", meta["class_name"]) for base, attr in used_attrs):
                errors.append(f"the target uses '{ns}' but it is not declared as an intra_class dependency")
    top = repo.top_level(tree)
    imported = {}
    for item in tree.body:
        if isinstance(item, ast.ImportFrom) and item.module and item.level == 0 \
                and item.module.split(".")[0] in repo.local_roots:
            for alias in item.names:
                imported[alias.asname or alias.name] = f"{item.module}.{alias.name}"
    for name in used_names:
        if name in top and name != meta["function_name"] and name != meta["class_name"]:
            ns = f"{module}.{name}"
            if ns not in declared and not any(d.startswith(ns + ".") for d in declared):
                errors.append(f"the target uses '{ns}' but it is not declared as an intra_file dependency")
        elif name in imported:
            ns = imported[name]
            if ns not in declared and not any(d.startswith(ns + ".") for d in declared) \
                    and repo.resolve(ns) is not None:
                errors.append(f"the target uses '{ns}' but it is not declared as a cross_file dependency")

    # ---- steps and tests
    steps = [s.strip() for s in meta["reference_steps"] if str(s).strip()]
    if not 3 <= len(steps) <= 12:
        errors.append(f"reference_steps has {len(steps)} steps (expected 5-10)")
    elif not 5 <= len(steps) <= 10:
        warnings.append(f"reference_steps has {len(steps)} steps (expected 5-10)")
    steps = [s if re.match(r"^\d+\.\s", s) else f"{i}. {s}" for i, s in enumerate(steps, 1)]

    test_ids = set()
    for tf in sorted((repo_dir / "tests").glob("test_*.py")):
        ttree = ast.parse(_read(tf))
        for item in ttree.body:
            if isinstance(item, ast.FunctionDef) and item.name.startswith("test"):
                test_ids.add(f"tests/{tf.name}::{item.name}")
    if len(test_ids) < 3:
        errors.append(f"only {len(test_ids)} test functions (need at least 3)")
    for t in meta["tests"]:
        if t not in test_ids:
            errors.append(f"meta.tests lists '{t}' but no such test function exists")
    missing = test_ids - set(meta["tests"])
    if missing:
        warnings.append(f"tests not listed in meta.tests: {sorted(missing)}")

    # ---- safety scan
    stdlib = _stdlib_names()
    for p in sorted(repo_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        rel = p.relative_to(repo_dir).as_posix()
        ptree = ast.parse(_read(p))
        for node in ast.walk(ptree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods = [node.module.split(".")[0]]
            for m in mods:
                if m in FORBIDDEN_MODULES:
                    errors.append(f"{rel} imports the forbidden module '{m}'")
                elif stdlib and m not in stdlib and m not in repo.local_roots and m != "pytest":
                    errors.append(f"{rel} imports '{m}', which is neither stdlib nor part of the task")
            if isinstance(node, ast.Call) and _call_name(node.func) in FORBIDDEN_CALLS:
                errors.append(f"{rel} calls the forbidden function '{_call_name(node.func)}'")

    # ---- naive solution
    naive_src = textwrap.dedent(meta["naive_solution"]).strip("\n")
    naive_ok = False
    try:
        ntree = ast.parse(naive_src)
        fns = [n for n in ntree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        if len(fns) != 1 or fns[0].name != meta["function_name"]:
            errors.append(f"naive_solution must be exactly one function named '{meta['function_name']}'")
        else:
            naive_ok = True
    except SyntaxError as e:
        errors.append(f"naive_solution has a syntax error: {e}")

    # ---- build the record (format of prompt/prompt_elements_final.jsonl)
    sig_end = (doc_node.lineno - 1) if doc_node else target.body[0].lineno - 1
    sig_lines = lines[target.lineno - 1:sig_end]
    doc_lines = lines[doc_node.lineno - 1:doc_node.end_lineno]
    body_lines = lines[doc_node.end_lineno:target.end_lineno]
    input_code = "\n".join(sig_lines).rstrip() + "\n\n" + "\n".join(doc_lines)
    reference_code = textwrap.dedent("\n".join(sig_lines + body_lines)).rstrip("\n") + "\n"

    def dep_text(selected):
        out = ""
        for t in DEP_TYPES:
            items = [ns for ns in deps[t] if ns in selected]
            if not items:
                continue
            out += DEP_HEADERS[t]
            for ns in items:
                info = repo.resolve(ns)
                out += repo.dependency_entry(ns, info) if info else f"{ns}\n\n"
        return out

    rng = random.Random(meta["task_id"])
    sampled = set(rng.sample(all_deps, max(1, len(all_deps) // 2))) if all_deps else set()
    doc_text = docstring.split("Input-Output Arguments")
    if len(doc_text) == 1:
        idx = docstring.find(":param")
        doc_text = [docstring[:idx], docstring[idx:]] if idx >= 0 else [docstring, ""]
    record = {
        "namespace": meta["namespace"],
        "type": meta["type"],
        "class_name": meta["class_name"] or None,
        "function_name": meta["function_name"],
        "dependency_all": dep_text(set(all_deps)),
        "dependency_sampled": dep_text(sampled),
        "contexts_above": "\n".join(lines[:target.lineno - 1]) + "\n",
        "contexts_below": "\n".join(lines[target.end_lineno:]),
        "input_code": input_code,
        "reference_steps": "\n".join(steps),
        "reference_code": reference_code,
        "task_id": meta["task_id"],
    }
    metadata = {
        "namespace": meta["namespace"],
        "type": meta["type"],
        "completion_path": f"{meta['task_id']}/repo/{meta['completion_path']}",
        "signature_position": [target.lineno, sig_end],
        "body_position": [doc_node.end_lineno + 1, target.end_lineno],
        "dependency": {t: list(deps[t]) for t in DEP_TYPES},
        "tests": sorted(test_ids),
        "requirement": {"Functionality": doc_text[0].strip(), "Arguments": doc_text[1].strip()},
        "indent": target.body[0].col_offset,
    }

    # ---- run the tests
    if run_tests and not errors:
        for seed in ("0", "1"):
            rc, out = _with_mutated_target(repo_dir, meta["completion_path"], None,
                                           lambda d: _run_pytest(d, seed))
            if rc != 0:
                errors.append(f"the reference implementation fails the tests (PYTHONHASHSEED={seed}):\n{out}")
                break
        indent = " " * target.body[0].col_offset
        stub = lines[:doc_node.end_lineno] + [indent + "raise NotImplementedError"] + lines[target.end_lineno:]
        rc, out = _with_mutated_target(repo_dir, meta["completion_path"], stub, _run_pytest)
        if rc == 0:
            errors.append("the tests still pass when the target body is replaced by `raise NotImplementedError`")
        if naive_ok:
            pad = " " * target.col_offset
            naive_lines = [(pad + ln) if ln.strip() else "" for ln in naive_src.split("\n")]
            mutated = lines[:target.lineno - 1] + naive_lines + lines[target.end_lineno:]
            rc, out = _with_mutated_target(repo_dir, meta["completion_path"], mutated, _run_pytest)
            if rc == 0:
                errors.append("the naive_solution passes all tests, so the task does not need repository "
                              "knowledge; make the tests depend on the dependencies' exact behavior")
        ratio = difflib.SequenceMatcher(None, naive_src, reference_code).ratio()
        if ratio > 0.9:
            warnings.append(f"naive_solution is {ratio:.0%} similar to the reference code")

    result = {"status": "pass" if not errors else "fail", "errors": errors, "warnings": warnings,
              "stats": {"dependencies": {t: len(deps[t]) for t in DEP_TYPES}, "steps": len(steps),
                        "tests": len(test_ids), "module_lines": len(lines)}}
    return result, {"record": record, "metadata": metadata}


def _save_result(task_dir, result):
    result = dict(result, checked_at=datetime.datetime.now().isoformat(timespec="seconds"),
                  fingerprint=_fingerprint(task_dir))
    (Path(task_dir) / VALIDATION_FILE).write_text(json.dumps(result, indent=2, ensure_ascii=False),
                                                   encoding="utf-8")
    return result


def _print_result(task_id, result):
    print(f"{task_id}: {result['status'].upper()}")
    for e in result["errors"]:
        print("  ERROR: " + e.replace("\n", "\n    "))
    for w in result["warnings"]:
        print("  warning: " + w)


def _task_dirs(tasks_dir):
    if not tasks_dir.exists():
        return []
    return sorted(p for p in tasks_dir.iterdir() if p.is_dir() and not p.name.startswith((".", "_")))


def cmd_check(task_ids, tasks_dir):
    if not _pytest_available():
        print("pytest is not installed for this Python. Run:  python -m pip install pytest")
        return 2
    failed = 0
    for tid in task_ids:
        task_dir = tasks_dir / tid
        if not task_dir.is_dir():
            print(f"{tid}: FAIL\n  ERROR: folder {task_dir} does not exist")
            failed += 1
            continue
        result, _ = check_task(task_dir)
        result = _save_result(task_dir, result)
        _print_result(tid, result)
        failed += result["status"] != "pass"
    return 1 if failed else 0


def _load_seeds(seeds_file=None):
    seeds_file = Path(seeds_file) if seeds_file else SEEDS_FILE
    seeds = {}
    if seeds_file.exists():
        for line in _read(seeds_file).splitlines():
            if line.strip():
                s = json.loads(line)
                seeds[s["task_id"]] = s
    return seeds


def cmd_build(tasks_dir, out_dir, seeds_file=None):
    if not _pytest_available():
        print("pytest is not installed for this Python. Run:  python -m pip install pytest")
        return 2
    seeds = _load_seeds(seeds_file)
    out_dir.mkdir(parents=True, exist_ok=True)
    accepted, rows = [], []
    seen_ns, seen_code = {}, []
    for task_dir in _task_dirs(tasks_dir):
        tid = task_dir.name
        vpath = task_dir / VALIDATION_FILE
        cached = json.loads(_read(vpath)) if vpath.exists() else None
        if cached is None or cached.get("fingerprint") != _fingerprint(task_dir):
            result, built = check_task(task_dir)
            cached = _save_result(task_dir, result)
        else:
            result, built = check_task(task_dir, run_tests=False)
            result = cached
        seed = seeds.get(tid, {})
        row = {"task_id": tid, "owner": seed.get("owner", ""), "domain": seed.get("domain", ""),
               "status": result["status"], "reason": "; ".join(result["errors"])[:300]}
        stats = result.get("stats", {})
        row.update({"intra_class": stats.get("dependencies", {}).get("intra_class", ""),
                    "intra_file": stats.get("dependencies", {}).get("intra_file", ""),
                    "cross_file": stats.get("dependencies", {}).get("cross_file", ""),
                    "steps": stats.get("steps", ""), "tests": stats.get("tests", "")})
        if result["status"] == "pass" and built:
            rec = built["record"]
            if rec["namespace"] in seen_ns:
                row.update(status="duplicate", reason=f"same namespace as {seen_ns[rec['namespace']]}")
            else:
                dup = None
                for other_id, code in seen_code:
                    sm = difflib.SequenceMatcher(None, rec["reference_code"], code)
                    if sm.real_quick_ratio() > DUPLICATE_RATIO and sm.quick_ratio() > DUPLICATE_RATIO \
                            and sm.ratio() > DUPLICATE_RATIO:
                        dup = other_id
                        break
                if dup:
                    row.update(status="duplicate", reason=f"reference code too similar to {dup}")
                else:
                    seen_ns[rec["namespace"]] = tid
                    seen_code.append((tid, rec["reference_code"]))
                    rec.update(owner=seed.get("owner"), domain=seed.get("domain"), seed=seed or None)
                    accepted.append(built)
        rows.append(row)

    with open(out_dir / "prompt_elements_gen.jsonl", "w", encoding="utf-8") as f:
        for b in accepted:
            f.write(json.dumps(b["record"], ensure_ascii=False) + "\n")
    with open(out_dir / "metadata_gen.jsonl", "w", encoding="utf-8") as f:
        for b in accepted:
            f.write(json.dumps(b["metadata"], ensure_ascii=False) + "\n")
    fields = ["task_id", "owner", "domain", "status", "intra_class", "intra_file", "cross_file",
              "steps", "tests", "reason"]
    with open(out_dir / "report.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    status = Counter(r["status"] for r in rows)
    print(f"tasks found: {len(rows)}  " + "  ".join(f"{k}: {v}" for k, v in sorted(status.items())))
    if accepted:
        recs = [b["record"] for b in accepted]
        n_deps = [sum(len(b["metadata"]["dependency"][t]) for t in DEP_TYPES) for b in accepted]
        n_steps = [r["reference_steps"].count("\n") + 1 for r in recs]
        print(f"accepted: {len(recs)}  methods: {sum(r['type'] == 'method' for r in recs)}  "
              f"functions: {sum(r['type'] == 'function' for r in recs)}")
        print(f"avg dependencies: {sum(n_deps) / len(n_deps):.2f}  avg steps: {sum(n_steps) / len(n_steps):.2f}")
        for t in DEP_TYPES:
            print(f"  tasks with {t}: {sum(1 for b in accepted if b['metadata']['dependency'][t])}")
        owners = Counter(str(r.get("owner")) for r in recs)
        print("per owner: " + "  ".join(f"{k}: {v}" for k, v in sorted(owners.items())))
    print(f"wrote {out_dir / 'prompt_elements_gen.jsonl'}")
    print(f"wrote {out_dir / 'metadata_gen.jsonl'}")
    print(f"wrote {out_dir / 'report.csv'}")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["check", "check-all", "build"])
    ap.add_argument("task_ids", nargs="*")
    ap.add_argument("--tasks-dir", type=Path, default=DEFAULT_TASKS_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--seeds", type=Path, help="seeds file for build (default datagen/seeds.jsonl)")
    args = ap.parse_args()
    tasks_dir = args.tasks_dir.resolve()
    if args.command == "check":
        if not args.task_ids:
            ap.error("check needs at least one task id")
        sys.exit(cmd_check(args.task_ids, tasks_dir))
    if args.command == "check-all":
        sys.exit(cmd_check([p.name for p in _task_dirs(tasks_dir)], tasks_dir))
    sys.exit(cmd_build(tasks_dir, args.out_dir.resolve(), args.seeds))


if __name__ == "__main__":
    main()
