#!/usr/bin/env python3
"""Create datagen/seeds.jsonl: one diversity "cell" per task to generate.

Every seed fixes the domain, method/function, how many dependencies of each
type, number of solution steps, a Python feature, the kind of repository
knowledge that makes the task impossible to guess, and the module size.
Values are spread evenly (each axis is balanced, combinations are shuffled),
so diversity comes from the seeds instead of from asking the model to "be
diverse".

Usage (from the Coding-Tutor folder):
  python datagen/make_seeds.py                 # 100 seeds per owner in topics.csv
  python datagen/make_seeds.py --per-owner 120
  python datagen/make_seeds.py --force         # overwrite an existing seeds.jsonl
"""

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

PYTHON_FEATURES = [
    "dataclasses", "generators and yield", "context managers", "decorators",
    "regular expressions", "custom exception classes", "collections.Counter or defaultdict",
    "heapq priority queues", "itertools", "functools (lru_cache, reduce, partial)",
    "datetime and timedelta arithmetic", "enum.Enum", "typing.NamedTuple",
    "properties and setters", "classmethods and staticmethods", "recursion",
    "sorting with composite keys", "string formatting and templates", "bisect",
    "json encoding and decoding", "dict and set comprehensions", "abstract base classes",
    "operator overloading (__eq__, __lt__, __add__)", "struct packing", "deque and sliding windows",
]

KNOWLEDGE_TRAPS = [
    "a project-specific normalization or cleaning helper with non-obvious rules",
    "a configuration constant or threshold whose value cannot be guessed",
    "a custom exception type that must be raised in one specific situation",
    "an ordering or tie-break rule that lives in a helper or key function",
    "a stateful side effect on instance attributes (counters, history, cache)",
    "a unit or format conversion helper (e.g. cents vs. dollars, ticks vs. seconds)",
    "a registry or lookup helper that resolves names or codes to objects",
    "a domain-specific scoring or weighting function",
    "an existing validation helper whose error messages or codes are checked by tests",
    "a data structure layout (tuple order, dict keys) defined elsewhere in the repository",
]

CONTEXT_SIZES = [
    ("short", "target module about 40-80 lines"),
    ("medium", "target module about 80-150 lines"),
    ("long", "target module about 150-250 lines"),
]
CONTEXT_WEIGHTS = [0.35, 0.50, 0.15]
DEP_TOTALS = [1, 2, 3, 4, 5, 6]
DEP_WEIGHTS = [0.16, 0.24, 0.22, 0.17, 0.12, 0.09]
STEP_COUNTS = [5, 6, 7, 8, 9, 10]
STEP_WEIGHTS = [0.08, 0.12, 0.18, 0.22, 0.22, 0.18]


def balanced(rng, values, n, weights=None):
    """A shuffled list of length n whose value counts follow the weights as closely as possible."""
    weights = weights or [1.0] * len(values)
    total = sum(weights)
    raw = [w / total * n for w in weights]
    counts = [int(r) for r in raw]
    for i in sorted(range(len(values)), key=lambda i: raw[i] - counts[i], reverse=True)[: n - sum(counts)]:
        counts[i] += 1
    out = [v for v, c in zip(values, counts) for _ in range(c)]
    rng.shuffle(out)
    return out


def split_dependencies(rng, total, kind):
    """Distribute `total` dependencies over the three types."""
    if kind == "method":
        deps = {"intra_class": 1, "intra_file": 0, "cross_file": 0}
        types, weights = ["intra_class", "intra_file", "cross_file"], [0.5, 0.2, 0.3]
    else:
        first = rng.choice(["intra_file", "cross_file"])
        deps = {"intra_class": 0, "intra_file": 0, "cross_file": 0}
        deps[first] = 1
        types, weights = ["intra_file", "cross_file"], [0.45, 0.55]
    for _ in range(total - 1):
        deps[rng.choices(types, weights)[0]] += 1
    return deps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--per-owner", type=int, default=100,
                    help="seeds per owner (84 clean tasks needed + about 20%% slack)")
    ap.add_argument("--topics", type=Path, default=HERE / "topics.csv")
    ap.add_argument("--out", type=Path, default=HERE / "seeds.jsonl")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--force", action="store_true", help="overwrite an existing seeds file")
    args = ap.parse_args()

    if args.out.exists() and not args.force:
        raise SystemExit(f"{args.out} already exists (tasks are keyed to it). Use --force to overwrite.")

    by_owner = defaultdict(list)
    with open(args.topics, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_owner[int(row["owner"])].append((row["domain"].strip(), row["description"].strip()))

    rng = random.Random(args.seed)
    seeds = []
    for owner in sorted(by_owner):
        domains = by_owner[owner]
        n = args.per_owner
        # round-robin over the owner's domains so consecutive seeds (one batch) differ in domain
        order = [domains[i % len(domains)] for i in range(n)]
        kinds = balanced(rng, ["method", "function"], n)
        totals = balanced(rng, DEP_TOTALS, n, DEP_WEIGHTS)
        steps = balanced(rng, STEP_COUNTS, n, STEP_WEIGHTS)
        features = balanced(rng, PYTHON_FEATURES, n)
        traps = balanced(rng, KNOWLEDGE_TRAPS, n)
        sizes = balanced(rng, CONTEXT_SIZES, n, CONTEXT_WEIGHTS)
        for i in range(n):
            domain, desc = order[i]
            deps = split_dependencies(rng, totals[i], kinds[i])
            seeds.append({
                "task_id": f"o{owner}_{i + 1:03d}",
                "owner": owner,
                "domain": domain,
                "domain_description": desc,
                "kind": kinds[i],
                "dependencies": deps,
                "total_dependencies": totals[i],
                "solution_steps": steps[i],
                "python_feature": features[i],
                "knowledge_trap": traps[i],
                "context_size": sizes[i][0],
                "context_hint": sizes[i][1],
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for s in seeds:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    print(f"wrote {len(seeds)} seeds to {args.out}")
    print("owners:", dict(Counter(s["owner"] for s in seeds)))
    print("kind:", dict(Counter(s["kind"] for s in seeds)))
    print("avg dependencies: %.2f" % (sum(s["total_dependencies"] for s in seeds) / len(seeds)))
    for t in ("intra_class", "intra_file", "cross_file"):
        print(f"  seeds with {t}: {sum(1 for s in seeds if s['dependencies'][t])}")
    print("avg steps: %.2f" % (sum(s["solution_steps"] for s in seeds) / len(seeds)))
    print("context sizes:", dict(Counter(s["context_size"] for s in seeds)))


if __name__ == "__main__":
    main()
