#!/usr/bin/env python3
"""Turn dialogues + post-test results into the verifier's training data.

Same samples as traver/verifier/preprocess_data.py (it calls the repository's build_model_data, so
each tutor turn becomes one sample whose label is the process reward computed from the final
outcome), with these differences:
- reads the post-test layout written by freerun/posttest.py (the `final` folder, or the
  round_<r> folders with the result of each dialogue's last round, as check_adjust_posttest does);
- creates the k-fold split of the generated tasks (namespaces.json) instead of reading the one
  shipped for EvoCodeBench; pass the same file to run_traver.py --namespace_file later;
- balances positives and negatives whichever is larger (the original assumed fewer positives);
- prints the pass rate per level and the approximate sample length, to check the data before training.

Output (the files traver/train_verifier.py reads):
  <output_dir>/verifier_data.jsonl, verifier_data_part<i>.jsonl, namespaces.json, stats.json

With --design (the group's two evaluation designs, split and folds from dataset/manifest.csv):
  <output_dir>/ours/            verifier_data_part_train.jsonl  balanced samples of the train tasks
                                verifier_data_eval.jsonl        all samples of the test tasks (never trained on)
  <output_dir>/cv5/fold<k>/     verifier_data_part_train.jsonl  balanced samples of the tasks outside fold k
                                verifier_data_eval.jsonl        all samples of fold k
  Train with: traver/train_verifier.py --data_dir <that folder> --eval_part eval
  Rules: tasks are split as a whole (every tutor turn of a task stays on one side), and positives and
  negatives are balanced inside each training set, not before splitting.

Example (from the Coding-Tutor folder):
  python freerun/build_verifier_data.py --dialogue_dir output/dialogue/vanilla \
      --posttest_dir output/student_posttest/vanilla --output_dir output/verifier_data
  python freerun/build_verifier_data.py --dialogue_dir output_gen/dialogue/vanilla \
      --posttest_dir output_gen/student_posttest/vanilla --output_dir output_gen/verifier_data --design both
"""

import argparse
import csv
import json
import random
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "traver" / "verifier"))

try:
    import torch  # noqa: F401  (data_utils imports torch.utils.data, which build_model_data does not need)
except ImportError:  # allow this CPU-only step on a machine without torch
    _torch = types.ModuleType("torch")
    _utils = types.ModuleType("torch.utils")
    _data = types.ModuleType("torch.utils.data")
    _data.Dataset = object
    _data.DataLoader = object
    _torch.utils, _utils.data = _utils, _data
    sys.modules.update({"torch": _torch, "torch.utils": _utils, "torch.utils.data": _data})
from data_utils import build_model_data  # noqa: E402

LEVELS = ["low_level", "med_level", "high_level"]


def read_jsonl(path):
    rows = []
    if Path(path).exists():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def outcome_labels(level_dir):
    """namespace -> 1 if any completion of the dialogue's final post-test passes, else 0."""
    final = level_dir / "final" / "test_results.jsonl"
    if final.exists():
        files = [final]
    else:  # round_1 ... round_R: a later round overrides an earlier one (the dialogue's last round wins)
        rounds = sorted((p for p in level_dir.glob("round_*") if p.is_dir()),
                        key=lambda p: int(p.name.split("_")[1]))
        files = [p / "test_results.jsonl" for p in rounds]
    labels = {}
    for f in files:
        current = {}
        for r in read_jsonl(f):
            current[r["namespace"]] = max(current.get(r["namespace"], 0), int(r["Result"] == "Pass"))
        labels.update(current)
    return labels


def balance(rows, seed):
    """All samples of the smaller class plus as many randomly drawn samples of the larger one."""
    rng = random.Random(seed)
    pos = [d for d in rows if d["label"] > 0]
    neg = [d for d in rows if d["label"] <= 0]
    m = min(len(pos), len(neg))
    out = rng.sample(pos, m) + rng.sample(neg, m)
    rng.shuffle(out)
    return out


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in rows:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def write_design_sets(args, all_data, elements, out_dir):
    with open(args.manifest, encoding="utf-8") as f:
        manifest = {r["task_id"]: r for r in csv.DictReader(f)}
    task_of = {e["namespace"]: str(e.get("task_id")) for e in elements}
    unknown = sorted({d["namespace"] for d in all_data if task_of.get(d["namespace"]) not in manifest})
    if unknown:
        sys.exit(f"{len(unknown)} dialogue tasks are not in {args.manifest}: {unknown[:3]}")
    row = lambda d: manifest[task_of[d["namespace"]]]  # noqa: E731
    sets = []
    if args.design in ("ours", "both"):
        sets.append(("ours", [d for d in all_data if row(d)["split"] == "train"],
                     [d for d in all_data if row(d)["split"] == "test"]))
    if args.design in ("cv5", "both"):
        folds = sorted({int(r["fold"]) for r in manifest.values()})
        for k in folds:
            sets.append((f"cv5/fold{k}", [d for d in all_data if int(row(d)["fold"]) != k],
                         [d for d in all_data if int(row(d)["fold"]) == k]))
    stats = {}
    for name, train, held_out in sets:
        train_set = train if args.no_balance else balance(train, args.seed)
        write_jsonl(out_dir / name / "verifier_data_part_train.jsonl", train_set)
        write_jsonl(out_dir / name / "verifier_data_eval.jsonl", held_out)
        tasks_train = {d["namespace"] for d in train}
        tasks_eval = {d["namespace"] for d in held_out}
        assert not tasks_train & tasks_eval, "a task is on both sides"
        stats[name] = {"train_tasks": len(tasks_train), "train_samples_raw": len(train),
                       "train_positive_raw": sum(d["label"] > 0 for d in train), "train_samples": len(train_set),
                       "eval_tasks": len(tasks_eval), "eval_samples": len(held_out),
                       "eval_positive": sum(d["label"] > 0 for d in held_out)}
        print(f"{name}: train {len(tasks_train)} tasks, {len(train)} samples ({stats[name]['train_positive_raw']} "
              f"positive) -> {len(train_set)} after balancing | eval {len(tasks_eval)} tasks, {len(held_out)} samples")
    with open(out_dir / "design_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"wrote {out_dir}")


def make_folds(namespaces, k, seed):
    ns = sorted(namespaces)
    random.Random(seed).shuffle(ns)
    return {"num_parts": k, "part_lists": [ns[i::k] for i in range(k)]}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompt_element_file", default="datagen/out/prompt_elements_gen.jsonl")
    ap.add_argument("--dialogue_dir", default="output/dialogue/vanilla")
    ap.add_argument("--posttest_dir", default="output/student_posttest/vanilla")
    ap.add_argument("--output_dir", default="output/verifier_data")
    ap.add_argument("--tutor_labels", nargs="*", default=None,
                    help="tutor folders to use (default: every folder in --dialogue_dir)")
    ap.add_argument("--levels", nargs="+", default=LEVELS, choices=LEVELS)
    ap.add_argument("--num_parts", type=int, default=5, help="folds; one verifier is trained per fold")
    ap.add_argument("--namespace_file", default=None,
                    help="reuse an existing split (default: <output_dir>/namespaces.json if it exists)")
    ap.add_argument("--no_balance", action="store_true")
    ap.add_argument("--design", choices=["ours", "cv5", "both"], default=None,
                    help="write the training sets of the group's designs (split/fold from --manifest)")
    ap.add_argument("--manifest", default=str(ROOT / "dataset" / "manifest.csv"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)
    elements = read_jsonl(args.prompt_element_file)
    template = (ROOT / "prompt" / "template" / "verifier.txt").read_text(encoding="utf-8")
    dialogue_dir, posttest_dir, out_dir = Path(args.dialogue_dir), Path(args.posttest_dir), Path(args.output_dir)
    labels_dirs = args.tutor_labels or sorted(p.name for p in dialogue_dir.iterdir() if p.is_dir())

    all_data, stats = [], {"per_level": {}}
    for tutor in labels_dirs:
        for level in args.levels:
            dialogues = read_jsonl(dialogue_dir / tutor / level / "simulated_dialogs.jsonl")
            labels = outcome_labels(posttest_dir / tutor / level)
            used = [d for d in dialogues if d["namespace"] in labels]
            if not dialogues:
                continue
            for d in used:
                d["outcome_label"] = labels[d["namespace"]]
                all_data.extend(build_model_data(elements, d, level, template))
            n_pass = sum(d["outcome_label"] for d in used)
            stats["per_level"][f"{tutor}/{level}"] = {
                "dialogues": len(dialogues), "with_posttest": len(used),
                "label_1": n_pass, "label_1_rate": round(n_pass / len(used), 3) if used else None}
            print(f"{tutor}/{level}: {len(dialogues)} dialogues, {len(used)} with post-test, "
                  f"label 1 (student passed): {n_pass}", flush=True)
            if len(used) < len(dialogues):
                print(f"  warning: {len(dialogues) - len(used)} dialogues have no post-test result yet")

    if not all_data:
        sys.exit("no samples: run run_dialogues.py and posttest.py first")
    if args.design:
        write_design_sets(args, all_data, elements, Path(args.output_dir))
        return
    pos = [d for d in all_data if d["label"] > 0]
    neg = [d for d in all_data if d["label"] <= 0]
    print(f"samples: {len(all_data)} ({len(pos)} from dialogues that passed, {len(neg)} from dialogues that failed)")
    if not pos or not neg:
        print("warning: all dialogues have the same outcome, so the verifier cannot learn anything from them. "
              "Check the pass rates above (the student model may be too strong or too weak).")
    if not args.no_balance and pos and neg:
        m = min(len(pos), len(neg))
        pos, neg = random.sample(pos, m), random.sample(neg, m)
    data = pos + neg
    random.shuffle(data)
    print(f"samples after balancing: {len(data)}")

    out_dir.mkdir(parents=True, exist_ok=True)
    ns_file = Path(args.namespace_file) if args.namespace_file else out_dir / "namespaces.json"
    task_ns = {d["namespace"] for d in all_data}
    if ns_file.exists():
        folds = json.loads(ns_file.read_text(encoding="utf-8"))
        missing = task_ns - {ns for part in folds["part_lists"] for ns in part}
        if missing:
            sys.exit(f"{len(missing)} tasks are not in {ns_file}; delete it to make a new split")
        print(f"using the split in {ns_file}")
    else:
        folds = make_folds(task_ns, args.num_parts, args.seed)
    with open(out_dir / "namespaces.json", "w", encoding="utf-8") as f:
        json.dump(folds, f, indent=2)

    with open(out_dir / "verifier_data.jsonl", "w", encoding="utf-8") as f:
        for d in data:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    part_of = {ns: i for i, part in enumerate(folds["part_lists"]) for ns in part}
    parts = [[] for _ in range(folds["num_parts"])]
    for d in data:
        parts[part_of[d["namespace"]]].append(d)
    for i, part in enumerate(parts):
        with open(out_dir / f"verifier_data_part{i}.jsonl", "w", encoding="utf-8") as f:
            for d in part:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
        n_pos = sum(d["label"] > 0 for d in part)
        print(f"part{i}: {len(folds['part_lists'][i])} tasks, {len(part)} samples ({n_pos} positive)")
    stats["parts"] = [len(p) for p in parts]
    stats["samples"] = len(data)

    try:  # approximate length in tokens, to choose --max_length for train_verifier.py
        import tiktoken
        enc = tiktoken.get_encoding("cl100k_base")
        lengths = sorted(len(enc.encode(d["prompt_response"])) for d in data)
        q = lambda p: lengths[min(len(lengths) - 1, int(p * len(lengths)))]  # noqa: E731
        stats["approx_tokens"] = {"p50": q(.5), "p90": q(.9), "p99": q(.99), "max": lengths[-1]}
        print(f"approx. sample length in tokens: p50 {q(.5)}, p90 {q(.9)}, p99 {q(.99)}, max {lengths[-1]} "
              f"(train_verifier.py truncates at --max_length, keeping the end)")
    except ImportError:
        pass
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
