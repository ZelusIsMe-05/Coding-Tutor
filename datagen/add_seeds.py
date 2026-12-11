#!/usr/bin/env python3
"""Append owner-1 seeds 101-200 to datagen/seeds.jsonl (existing seeds are never touched).

Goal: train and test each get 10 domains x 10 tasks.
  - 6 old domains: test already has 10 each (001-060); train has 6-7 each,
    so train gets +4 (annotation_corpora, text_retrieval) or +3 (the other four).
  - 4 new domains: 20 seeds each, alternating test/train.
Seeds are interleaved so that every batch of 4 mixes domains and both splits
advance together. The split is NOT written into the seed (run_gen.py puts the
whole seed into the prompt); it goes to dataset/manifest.csv via freerun/make_split.py assign.

Usage (from the Coding-Tutor folder):
  python datagen/add_seeds.py            # dry run: print the plan
  python datagen/add_seeds.py --write    # append seeds + write datagen/state/new_split_101_200.csv
"""

import argparse
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from make_seeds import (CONTEXT_SIZES, CONTEXT_WEIGHTS, DEP_TOTALS, DEP_WEIGHTS, KNOWLEDGE_TRAPS,  # noqa: E402
                        PYTHON_FEATURES, STEP_COUNTS, STEP_WEIGHTS, balanced, split_dependencies)

SEEDS_FILE = HERE / "seeds.jsonl"
SPLIT_OUT = HERE / "state" / "new_split_101_200.csv"
FIRST_ID, OWNER = 101, 1

OLD_TOPUP = {  # domain -> extra train seeds
    "annotation_corpora": 4, "text_retrieval": 4,
    "morphology": 3, "ngram_models": 3, "string_similarity": 3, "tokenization": 3,
}
NEW_DOMAINS = [
    ("text_classification", "bag-of-words features, Naive Bayes and logistic scoring, label encoding, "
                            "train/test splits, precision/recall/F1 and confusion matrices"),
    ("sequence_labeling", "part-of-speech and named-entity tagging, HMM and Viterbi decoding, "
                          "BIO/IOB span conversion, tag transition counts"),
    ("vector_semantics", "co-occurrence matrices, PMI weighting, cosine similarity, "
                         "nearest-neighbour lookup and analogies over word vectors"),
    ("nlp_evaluation", "BLEU, ROUGE, WER/CER, span-level F1, corpus-level score aggregation "
                       "and bootstrap significance"),
]
PER_NEW = 20


def plan(old_desc):
    """List of (domain, description, split) in generation order."""
    items = []  # (ideal position, domain order, k, domain, desc, split)
    domains = [(d, old_desc[d], n, None) for d, n in OLD_TOPUP.items()] + \
              [(d, desc, PER_NEW, "alt") for d, desc in NEW_DOMAINS]
    for order, (d, desc, n, mode) in enumerate(domains):
        for k in range(n):
            split = "train" if mode is None else ("test" if k % 2 == 0 else "train")
            items.append(((k + 0.5) / n, order, k, d, desc, split))
    items.sort()
    return [(d, desc, split) for _, _, _, d, desc, split in items]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--seed", type=int, default=2027)
    args = ap.parse_args()

    lines = [l for l in SEEDS_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]
    existing = [json.loads(l) for l in lines]
    ids = {s["task_id"] for s in existing}
    new_ids = [f"{FIRST_ID + i:03d}" for i in range(100)]  # owner-1 ids are plain numbers since 2026-12-11
    if ids & set(new_ids):
        sys.exit(f"some of {new_ids[0]}-{new_ids[-1]} already exist in {SEEDS_FILE}; nothing written")
    old_desc = {s["domain"]: s["domain_description"] for s in existing if s["owner"] == OWNER}

    order = plan(old_desc)
    n = len(order)
    assert n == 100, n
    # no batch of 4 may repeat a domain
    for b in range(0, n, 4):
        doms = [d for d, _, _ in order[b:b + 4]]
        assert len(set(doms)) == len(doms), (b, doms)

    rng = random.Random(args.seed)
    kinds = balanced(rng, ["method", "function"], n)
    totals = balanced(rng, DEP_TOTALS, n, DEP_WEIGHTS)
    steps = balanced(rng, STEP_COUNTS, n, STEP_WEIGHTS)
    features = balanced(rng, PYTHON_FEATURES, n)
    traps = balanced(rng, KNOWLEDGE_TRAPS, n)
    sizes = balanced(rng, CONTEXT_SIZES, n, CONTEXT_WEIGHTS)
    seeds, splits = [], []
    for i, (domain, desc, split) in enumerate(order):
        seeds.append({
            "task_id": new_ids[i], "owner": OWNER, "domain": domain, "domain_description": desc,
            "kind": kinds[i], "dependencies": split_dependencies(rng, totals[i], kinds[i]),
            "total_dependencies": totals[i], "solution_steps": steps[i], "python_feature": features[i],
            "knowledge_trap": traps[i], "context_size": sizes[i][0], "context_hint": sizes[i][1],
        })
        splits.append((new_ids[i], split))

    for b in range(0, n, 4):
        print(" | ".join(f"{s['task_id']} {s['domain'][:14]:14} {sp:5}"
                         for s, (_, sp) in zip(seeds[b:b + 4], splits[b:b + 4])))
    print("per domain/split:", sorted(Counter((s["domain"], sp) for s, (_, sp) in zip(seeds, splits)).items()))
    print("kind:", dict(Counter(s["kind"] for s in seeds)), " sizes:", dict(Counter(s["context_size"] for s in seeds)))

    if not args.write:
        print("\ndry run; pass --write to append.")
        return
    with open(SEEDS_FILE, "a", encoding="utf-8") as f:
        for s in seeds:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    SPLIT_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(SPLIT_OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task_id", "split"])
        w.writerows(splits)
    print(f"\nappended {len(seeds)} seeds to {SEEDS_FILE} (now {len(existing) + len(seeds)}); split plan in {SPLIT_OUT}")


if __name__ == "__main__":
    main()
