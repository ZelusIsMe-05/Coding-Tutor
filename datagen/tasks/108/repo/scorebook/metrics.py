"""Corpus metrics defined by additive per-segment statistics.

A corpus score is never an average of segment scores: the segment statistics are
summed column by column and the metric's formula is applied to the sums.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence, Tuple

Stats = Tuple[float, ...]


@dataclass(frozen=True)
class Metric:
    """A corpus metric: per-segment statistics plus the formula that scores their column sums."""

    name: str
    segment_stats: Callable[[str, str], Stats]
    from_totals: Callable[[Sequence[float]], float]
    higher_is_better: bool = True


METRICS: Dict[str, Metric] = {}


def metric(name: str, from_totals: Callable[[Sequence[float]], float], higher_is_better: bool = True):
    """Decorator that registers a (hypothesis, reference) statistics function as a named corpus metric."""
    def register(stats_fn: Callable[[str, str], Stats]) -> Callable[[str, str], Stats]:
        if name in METRICS:
            raise ValueError(f"metric {name!r} is already registered")
        METRICS[name] = Metric(name, stats_fn, from_totals, higher_is_better)
        return stats_fn
    return register


def get_metric(name: str) -> Metric:
    """Look up a registered metric by case-insensitive name; raises KeyError for unknown names."""
    return METRICS[name.strip().lower()]


def words(text: str) -> List[str]:
    """Lower-cased whitespace tokens, the unit every word-level metric here counts in."""
    return text.lower().split()


def edit_distance(hyp: Sequence[str], ref: Sequence[str]) -> int:
    """Levenshtein distance between two token sequences, every edit costing 1."""
    prev = list(range(len(ref) + 1))
    for i, h in enumerate(hyp, 1):
        cur = [i] + [0] * len(ref)
        for j, r in enumerate(ref, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (h != r))
        prev = cur
    return prev[-1]


def _error_rate(totals: Sequence[float]) -> float:
    edits, ref_len = totals
    return edits / ref_len if ref_len else 0.0


def _dice(totals: Sequence[float]) -> float:
    matches, hyp_len, ref_len = totals
    return 2.0 * matches / (hyp_len + ref_len) if hyp_len + ref_len else 0.0


@metric("wer", from_totals=_error_rate, higher_is_better=False)
def wer_stats(hypothesis: str, reference: str) -> Stats:
    """(word edits, reference length) for one segment; the corpus WER is total edits over total length."""
    hyp, ref = words(hypothesis), words(reference)
    return edit_distance(hyp, ref), len(ref)


@metric("cer", from_totals=_error_rate, higher_is_better=False)
def cer_stats(hypothesis: str, reference: str) -> Stats:
    """(character edits, reference length) for one segment, ignoring spaces."""
    hyp, ref = hypothesis.replace(" ", ""), reference.replace(" ", "")
    return edit_distance(hyp, ref), len(ref)


@metric("unigram_f", from_totals=_dice)
def unigram_stats(hypothesis: str, reference: str) -> Stats:
    """(clipped unigram matches, hypothesis length, reference length) for one segment."""
    hyp, ref = words(hypothesis), words(reference)
    matches = sum((Counter(hyp) & Counter(ref)).values())
    return matches, len(hyp), len(ref)
