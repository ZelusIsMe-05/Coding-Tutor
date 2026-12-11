#!/usr/bin/env python3
"""Organise the tasks as dataset/<domain>/{train,test}/ and build flat bundles for running them.

dataset/manifest.csv (task_id, domain, split, fold) is the single source of truth: one row per task, written
by `assign`, only ever appended to, no random seed involved. task_id ("001") is the same id as in datagen/tasks
and datagen/seeds.jsonl. datagen/tasks/ and output_gen/ stay the master copies (run_gen.py and the Kaggle runs keep writing there); `build` and `bundle` copy from
them and can be re-run at any time, e.g. after new tasks or new dialogues.

Two evaluation designs use the same tasks and the same vanilla dialogues:
  ours  one verifier trained on the train tasks; vanilla and TRAVER are compared on the test tasks.
  cv5   the authors' 5-fold scheme over all tasks. Inside every (domain, split) group, the j-th task by id
        goes to fold j mod 5, so each fold holds 2 train + 2 test tasks of every domain. Verifier k is
        trained on the other four folds and TRAVER runs on fold k.

  python freerun/make_split.py assign test  001-060           # add tasks (fold continues round-robin)
  python freerun/make_split.py build                         # rebuild dataset/<domain>/{train,test}/
  python freerun/make_split.py bundle ours                   # bundles/ours/{train,test} (+ test/namespaces.json)
  python freerun/make_split.py bundle cv5                    # bundles/cv5 (+ namespaces.json, 5 part_lists)
  python freerun/make_split.py status

dataset/<domain>/<split>/ (only tasks that passed validation):
  tasks.csv                     task_id, fold, namespace, kind
  tasks/<task_id>/              copy of datagen/tasks/<task_id>
  output/dialogue/<method>/<tutor>/<level>/simulated_dialogs.jsonl (+ .json)
  output/student_posttest/<method>/<tutor>/<level>/final/*.jsonl and <method>/<tutor>/summary.json

A bundle is flat, the layout the Kaggle pipeline expects: tasks/, tasks.csv, out/ (prompt_elements_gen.jsonl,
metadata_gen.jsonl, seeds.jsonl, from datagen/validate.py build), output/ as above, and for cv5 namespaces.json
in the authors' format (pass it to build_verifier_data.py --namespace_file and run_traver.py --namespace_file).
"""

import argparse
import csv
import json
import re
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"
MANIFEST = DATASET / "manifest.csv"
MASTER_TASKS = ROOT / "datagen" / "tasks"
SEEDS_FILE = ROOT / "datagen" / "seeds.jsonl"
FIELDS = ["task_id", "domain", "split", "fold"]
SPLITS = ("train", "test")
NUM_FOLDS = 5
K_LIST = (1, 3, 5, 10)


# pass_at_k and summarize: same as freerun/posttest.py, copied so that this script needs no extra packages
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


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_manifest():
    if not MANIFEST.exists():
        return []
    with open(MANIFEST, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["fold"] = int(r["fold"])
    return rows


def expand(spec):
    """'001-060' or '007' -> list of task ids."""
    m = re.fullmatch(r"(\d+)(?:-(\d+))?", spec)
    if not m:
        sys.exit(f"bad task range: {spec} (expected e.g. 001-060)")
    a, b = int(m.group(1)), int(m.group(2) or m.group(1))
    return [f"{i:03d}" for i in range(a, b + 1)]


def load_seeds():
    return {r["task_id"]: r for r in read_jsonl(SEEDS_FILE)}


def task_info():
    """task_id -> {namespace, kind, passed} for every generated task."""
    info = {}
    for d in sorted(p for p in MASTER_TASKS.iterdir() if p.is_dir() and not p.name.startswith((".", "_"))):
        meta, val = d / "meta.json", d / "_validation.json"
        if not meta.exists():
            continue
        ok = val.exists() and json.loads(val.read_text(encoding="utf-8")).get("status") == "pass"
        m = json.loads(meta.read_text(encoding="utf-8"))
        info[d.name] = {"namespace": m["namespace"], "kind": m["type"], "passed": ok}
    return info


def copy_task(task_id, dst):
    shutil.copytree(MASTER_TASKS / task_id, dst / task_id, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))


def copy_results(source, dst, keep):
    """Copy every dialogue / post-test file of `source` (an output_gen-like folder), keeping only the
    rows whose namespace is in `keep`, and recompute each tutor's summary.json on those rows."""
    counts = {}
    for f in sorted(source.glob("dialogue/*/*/*/simulated_dialogs.jsonl")):
        rows = [r for r in read_jsonl(f) if r["namespace"] in keep]
        if not rows:
            continue
        rel = f.relative_to(source)
        write_jsonl(dst / rel, rows)
        with open((dst / rel).with_suffix(".json"), "w", encoding="utf-8") as fw:
            json.dump(rows, fw, ensure_ascii=False, indent=2)
        counts[str(rel.parent).replace("\\", "/")] = len(rows)
    for tutor_dir in sorted(source.glob("student_posttest/*/*")):
        summary = {}
        for f in sorted(tutor_dir.glob("*/*/*.jsonl")):
            rows = [r for r in read_jsonl(f) if r["namespace"] in keep]
            if rows:
                write_jsonl(dst / f.relative_to(source), rows)
        for rd in sorted(p for p in tutor_dir.glob("*/*") if p.is_dir()):
            comp, res = rd / "completion.jsonl", rd / "test_results.jsonl"
            if not (comp.exists() and res.exists()):
                continue
            result = {(r["namespace"], r["completion"]): r["Result"] for r in read_jsonl(res)}
            rows = [dict(r, Result=result.get((r["namespace"], r["completion"]), "Fail"))
                    for r in read_jsonl(comp) if r["namespace"] in keep]
            if rows:
                summary[f"{rd.parent.name}/{rd.name}"] = summarize(rows)
        if summary:
            out = dst / tutor_dir.relative_to(source) / "summary.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return counts


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def check_leaks(rows, info):
    """Every namespace must belong to exactly one task, and every task to one split and one fold."""
    seen = defaultdict(set)
    for r in rows:
        if r["task_id"] in info:
            seen[info[r["task_id"]]["namespace"]].add(r["task_id"])
    both = [ns for ns, ids in seen.items() if len(ids) > 1]
    if both:
        sys.exit(f"LEAK: {len(both)} namespaces belong to more than one task: {both[:5]}")


# --------------------------------------------------------------------------- commands

def cmd_assign(args):
    rows = read_manifest()
    seeds = load_seeds()
    by_id = {r["task_id"]: r for r in rows}
    group_size = Counter((r["domain"], r["split"]) for r in rows)
    new = []
    for tid in sorted({t for spec in args.tasks for t in expand(spec)}):
        if tid not in seeds:
            sys.exit(f"{tid} is not in {SEEDS_FILE}")
        if tid in by_id:
            if by_id[tid]["split"] != args.split:
                sys.exit(f"{tid} is already in {by_id[tid]['split']}: a task never changes side")
            continue
        key = (seeds[tid]["domain"], args.split)
        row = {"task_id": tid, "domain": key[0], "split": args.split, "fold": group_size[key] % NUM_FOLDS}
        group_size[key] += 1
        by_id[tid] = row
        new.append(row)
    DATASET.mkdir(exist_ok=True)
    first = not MANIFEST.exists()
    with open(MANIFEST, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if first:
            w.writeheader()
        w.writerows(new)
    print(f"added {len(new)} tasks to {args.split}; {MANIFEST} now has {len(by_id)} tasks "
          f"({dict(Counter(r['split'] for r in by_id.values()))})")


def cmd_build(args):
    rows = read_manifest()
    if not rows:
        sys.exit(f"{MANIFEST} is empty: run `assign` first")
    info = task_info()
    check_leaks(rows, info)
    source = Path(args.source)
    groups = defaultdict(list)
    for r in sorted(rows, key=lambda r: r["task_id"]):
        groups[(r["domain"], r["split"])].append(r)
    for domain in sorted({r["domain"] for r in rows}):
        shutil.rmtree(DATASET / domain, ignore_errors=True)

    table = []
    for (domain, split), members in sorted(groups.items()):
        ready = [r for r in members if r["task_id"] in info and info[r["task_id"]]["passed"]]
        root = DATASET / domain / split
        (root / "tasks").mkdir(parents=True)
        for r in ready:
            copy_task(r["task_id"], root / "tasks")
        write_csv(root / "tasks.csv", ["task_id", "fold", "namespace", "kind"],
                  [[r["task_id"], r["fold"], info[r["task_id"]]["namespace"], info[r["task_id"]]["kind"]]
                   for r in ready])
        counts = copy_results(source, root / "output", {info[r["task_id"]]["namespace"] for r in ready})
        table.append((domain, split, len(ready), len(members), sum(counts.values())))
    print_table(table)


def print_table(table, dialogues=True):
    by_domain = defaultdict(dict)
    for domain, split, ready, assigned, dialogues in table:
        by_domain[domain][split] = (ready, assigned, dialogues)
    print(f"{'domain':22} {'train ready/assigned':>21} {'test ready/assigned':>20}"
          + (f" {'dialogues train/test':>21}" if dialogues else ""))
    tot = Counter()
    for domain, d in sorted(by_domain.items()):
        tr, te = d.get("train", (0, 0, 0)), d.get("test", (0, 0, 0))
        print(f"{domain:22} {tr[0]:>12}/{tr[1]:<8} {te[0]:>11}/{te[1]:<8}"
              + (f" {tr[2]:>12}/{te[2]:<8}" if dialogues else ""))
        for i, k in enumerate(("train_ready", "train_assigned", "train_dialogues")):
            tot[k] += tr[i]
        for i, k in enumerate(("test_ready", "test_assigned", "test_dialogues")):
            tot[k] += te[i]
    print(f"{'total':22} {tot['train_ready']:>12}/{tot['train_assigned']:<8} {tot['test_ready']:>11}/"
          f"{tot['test_assigned']:<8}"
          + (f" {tot['train_dialogues']:>12}/{tot['test_dialogues']:<8}" if dialogues else ""))


def make_bundle(dst, members, info, seeds, source):
    """A flat folder with the ready tasks of `members`, their prompt elements and their results."""
    ready = [r for r in sorted(members, key=lambda r: r["task_id"])
             if r["task_id"] in info and info[r["task_id"]]["passed"]]
    (dst / "tasks").mkdir(parents=True)
    for r in ready:
        copy_task(r["task_id"], dst / "tasks")
    write_csv(dst / "tasks.csv", ["task_id", "domain", "split", "fold", "namespace", "kind"],
              [[r["task_id"], r["domain"], r["split"], r["fold"],
                info[r["task_id"]]["namespace"], info[r["task_id"]]["kind"]] for r in ready])
    write_jsonl(dst / "out" / "seeds.jsonl", [seeds[r["task_id"]] for r in ready])
    if ready:
        proc = subprocess.run([sys.executable, str(ROOT / "datagen" / "validate.py"), "build",
                               "--tasks-dir", str(dst / "tasks"), "--out-dir", str(dst / "out"),
                               "--seeds", str(dst / "out" / "seeds.jsonl")],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            sys.exit(f"validate.py build failed for {dst}:\n{proc.stdout}\n{proc.stderr}")
        n_elements = len(read_jsonl(dst / "out" / "prompt_elements_gen.jsonl"))
        if n_elements != len(ready):
            sys.exit(f"{dst}: validate.py build accepted {n_elements} of {len(ready)} tasks, see out/report.csv")
    counts = copy_results(source, dst / "output", {info[r["task_id"]]["namespace"] for r in ready})
    print(f"{dst}: {len(ready)} tasks ready of {len(members)} assigned; "
          + (", ".join(f"{k} {n}" for k, n in counts.items()) or "no dialogues yet"))
    return ready


def cmd_bundle(args):
    rows = read_manifest()
    if not rows:
        sys.exit(f"{MANIFEST} is empty: run `assign` first")
    info = task_info()
    check_leaks(rows, info)
    seeds, source = load_seeds(), Path(args.source)
    out = Path(args.out) / args.design
    shutil.rmtree(out, ignore_errors=True)
    if args.design == "ours":
        for split in SPLITS:
            ready = make_bundle(out / split, [r for r in rows if r["split"] == split], info, seeds, source)
            if split == "test":  # one verifier (part0) for every test task, in the authors' format
                ns = [info[r["task_id"]]["namespace"] for r in ready]
                (out / split / "namespaces.json").write_text(json.dumps(
                    {"namespaces_all": ns, "num_parts": 1, "part_lists": [ns]}, indent=4), encoding="utf-8")
    else:
        ready = make_bundle(out, rows, info, seeds, source)
        parts = [[info[r["task_id"]]["namespace"] for r in ready if r["fold"] == k] for k in range(NUM_FOLDS)]
        (out / "namespaces.json").write_text(json.dumps(
            {"namespaces_all": [ns for p in parts for ns in p], "num_parts": NUM_FOLDS, "part_lists": parts},
            indent=4), encoding="utf-8")
        print(f"{out / 'namespaces.json'}: part sizes {[len(p) for p in parts]}")
    pending = sum(1 for r in rows if not (r["task_id"] in info and info[r["task_id"]]["passed"]))
    if pending:
        print(f"note: {pending} assigned tasks are not generated yet, so this bundle is incomplete")


def cmd_status(args):
    rows = read_manifest()
    info = task_info()
    table = []
    groups = defaultdict(list)
    for r in rows:
        groups[(r["domain"], r["split"])].append(r)
    for (domain, split), members in sorted(groups.items()):
        ready = sum(1 for r in members if r["task_id"] in info and info[r["task_id"]]["passed"])
        table.append((domain, split, ready, len(members), 0))
    print_table(table, dialogues=False)
    folds = Counter((r["fold"], r["split"]) for r in rows)
    print("fold sizes (train+test):", ", ".join(f"{k}: {folds[(k, 'train')]}+{folds[(k, 'test')]}"
                                                 for k in range(NUM_FOLDS)))
    unassigned = sorted(t for t in info if t not in {r["task_id"] for r in rows})
    if unassigned:
        print(f"generated but not in the manifest: {len(unassigned)} ({', '.join(unassigned[:8])} ...)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("assign", help="add tasks to one side of the split (never moves a task)")
    p.add_argument("split", choices=SPLITS)
    p.add_argument("tasks", nargs="+", help="task ids or ranges, e.g. 001-060")
    p.set_defaults(func=cmd_assign)
    p = sub.add_parser("build", help="rebuild dataset/<domain>/{train,test}/")
    p.add_argument("--source", default=str(ROOT / "output_gen"), help="collected results (dialogues, post-tests)")
    p.set_defaults(func=cmd_build)
    p = sub.add_parser("bundle", help="flat folder for running one evaluation design")
    p.add_argument("design", choices=["ours", "cv5"])
    p.add_argument("--out", default=str(ROOT / "bundles"))
    p.add_argument("--source", default=str(ROOT / "output_gen"), help="collected results (dialogues, post-tests)")
    p.set_defaults(func=cmd_bundle)
    p = sub.add_parser("status")
    p.set_defaults(func=cmd_status)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
