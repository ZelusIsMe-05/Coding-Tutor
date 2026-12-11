#!/usr/bin/env python3
"""Score held-out verifier samples with a trained verifier and report how well it separates them.

Reads a verifier_data_eval.jsonl written by build_verifier_data.py --design (samples of tasks the verifier
never saw) and reports:
  AUC   probability that a turn of a dialogue the student passed scores higher than a turn of a failed one
        (0.5 = chance, 1.0 = perfect);
  MSE   against the label (t/T for passed dialogues, 0 for failed ones);
  mean score of positive and negative samples.
Inputs are encoded exactly as in training (padding to --max_length, truncation from the left).

Example (Colab / Kaggle, GPU):
  python freerun/eval_verifier.py --base_model mistralai/Mistral-7B-v0.1 \
      --verifier output/verifier_model/ours/part0/pytorch_model.bin \
      --data_file output/verifier_data/ours/verifier_data_eval.jsonl --max_length 2200 --bf16
"""

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "traver"))


def auc(scores, positive):
    """Rank-based AUC (Mann-Whitney U), ties counted as one half."""
    pairs = sorted(zip(scores, positive))
    n_pos = sum(positive)
    n_neg = len(positive) - n_pos
    if not n_pos or not n_neg:
        return None
    rank_sum, i = 0.0, 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + 1 + j) / 2  # ranks i+1 .. j share their average
        rank_sum += avg_rank * sum(1 for k in range(i, j) if pairs[k][1])
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base_model", required=True)
    ap.add_argument("--verifier", required=True, help="pytorch_model.bin written by train_verifier.py")
    ap.add_argument("--data_file", required=True)
    ap.add_argument("--max_length", type=int, default=2200, help="same value as in training")
    ap.add_argument("--limit", type=int, default=0, help="score a random subset of this size (0 = all)")
    ap.add_argument("--bf16", action="store_true", help="bf16 compute (A100/L4); default fp16 (T4)")
    ap.add_argument("--out", default=None, help="write per-sample scores and metrics next to this path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    import torch
    from verifier.model_utils import load_model

    rows = [json.loads(l) for l in open(args.data_file, encoding="utf-8") if l.strip()]
    if args.limit and args.limit < len(rows):
        rows = random.Random(args.seed).sample(rows, args.limit)
    model, tokenizer = load_model(base_model_name_or_path=args.base_model, trained_verifier_model_path=args.verifier,
                                  fp16=not args.bf16, bf16=args.bf16)
    model.eval()
    device = next(model.parameters()).device
    scores = []
    with torch.no_grad():
        for i, r in enumerate(rows, 1):
            enc = tokenizer.encode_plus(r["prompt_response"], padding="max_length", max_length=args.max_length,
                                        truncation=True, return_tensors="pt")
            out = model(input_ids=enc["input_ids"].to(device), attention_mask=enc["attention_mask"].to(device))
            scores.append(float(out["score"].float().item()))
            if i % 100 == 0:
                print(f"{i}/{len(rows)} scored", flush=True)

    labels = [float(r["label"]) for r in rows]
    positive = [l > 0 for l in labels]
    pos = [s for s, p in zip(scores, positive) if p]
    neg = [s for s, p in zip(scores, positive) if not p]
    metrics = {
        "samples": len(rows), "positive": len(pos), "negative": len(neg),
        "auc": auc(scores, positive),
        "mse": sum((s - l) ** 2 for s, l in zip(scores, labels)) / len(rows),
        "mean_score_positive": sum(pos) / len(pos) if pos else None,
        "mean_score_negative": sum(neg) / len(neg) if neg else None,
    }
    print(json.dumps(metrics, indent=2))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out.with_suffix(".scores.jsonl"), "w", encoding="utf-8") as f:
            for r, s in zip(rows, scores):
                f.write(json.dumps({"namespace": r["namespace"], "label": r["label"], "score": s}) + "\n")
        out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print("wrote", out.with_suffix(".metrics.json"))


if __name__ == "__main__":
    main()
