"""Corpus-level evaluation metrics.

Every metric takes parallel sequences of hypotheses and references, one
string per segment, and returns a single corpus score.
"""

from collections import Counter
from typing import List, Sequence


def _words(text: str) -> List[str]:
    """Lower-cased whitespace tokens."""
    return text.lower().split()


def _check(hypotheses: Sequence[str], references: Sequence[str]) -> None:
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length")
    if not references:
        raise ValueError("at least one segment is required")


def edit_distance(source: Sequence, target: Sequence) -> int:
    """Levenshtein distance between two sequences, with unit costs."""
    prev = list(range(len(target) + 1))
    for i, a in enumerate(source, 1):
        cur = [i]
        for j, b in enumerate(target, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1]


def exact_match(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Share of segments whose hypothesis equals the reference, ignoring case and spacing."""
    _check(hypotheses, references)
    hits = sum(_words(h) == _words(r) for h, r in zip(hypotheses, references))
    return hits / len(references)


def token_f1(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Mean over segments of the F1 between hypothesis and reference token multisets."""
    _check(hypotheses, references)
    total = 0.0
    for h, r in zip(hypotheses, references):
        hyp, ref = Counter(_words(h)), Counter(_words(r))
        if not hyp and not ref:
            total += 1.0
            continue
        overlap = sum((hyp & ref).values())
        if overlap:
            precision = overlap / sum(hyp.values())
            recall = overlap / sum(ref.values())
            total += 2 * precision * recall / (precision + recall)
    return total / len(references)


def word_error_rate(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Word edit distance summed over segments, divided by the total number of reference words."""
    _check(hypotheses, references)
    edits = sum(edit_distance(_words(h), _words(r)) for h, r in zip(hypotheses, references))
    return edits / max(sum(len(_words(r)) for r in references), 1)


def char_error_rate(hypotheses: Sequence[str], references: Sequence[str]) -> float:
    """Character edit distance summed over segments, divided by the total reference length."""
    _check(hypotheses, references)
    edits = sum(edit_distance(h, r) for h, r in zip(hypotheses, references))
    return edits / max(sum(len(r) for r in references), 1)
