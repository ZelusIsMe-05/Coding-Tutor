"""Metric definitions: per-sentence sufficient statistics and the final formula."""

import string
from collections import Counter
from dataclasses import dataclass
from enum import Enum
from typing import Callable, List, Sequence, Tuple

Stats = Tuple[float, ...]


class MetricId(Enum):
    """Identifier of every metric plumbline implements; the value is its canonical name."""

    WER = "wer"
    CER = "cer"
    TOKEN_F1 = "token_f1"


class Direction(Enum):
    """Whether a larger or a smaller score means a better system."""

    LOWER_IS_BETTER = -1
    HIGHER_IS_BETTER = 1


@dataclass(frozen=True)
class Scorer:
    """One metric.

    ``stats(hypothesis, reference)`` returns a tuple of additive sufficient statistics
    for one sentence pair; ``finish(totals)`` turns statistics (one sentence's, or
    summed column-wise over many sentences) into the score.
    """

    metric: MetricId
    direction: Direction
    stats: Callable[[str, str], Stats]
    finish: Callable[[Sequence[float]], float]


def normalize(text: str) -> List[str]:
    """Lower-case, split on whitespace, strip punctuation from both ends of each token, drop empty tokens."""
    tokens = (token.strip(string.punctuation) for token in text.lower().split())
    return [token for token in tokens if token]


def edit_distance(source: Sequence, target: Sequence) -> int:
    """Levenshtein distance with unit costs, over any two sequences."""
    prev = list(range(len(target) + 1))
    for i, a in enumerate(source, start=1):
        cur = [i]
        for j, b in enumerate(target, start=1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (a != b)))
        prev = cur
    return prev[-1]


def _word_errors(hypothesis: str, reference: str) -> Stats:
    hyp, ref = normalize(hypothesis), normalize(reference)
    return (edit_distance(hyp, ref), len(ref))


def _char_errors(hypothesis: str, reference: str) -> Stats:
    hyp, ref = " ".join(normalize(hypothesis)), " ".join(normalize(reference))
    return (edit_distance(hyp, ref), len(ref))


def _error_rate(totals: Sequence[float]) -> float:
    errors, length = totals
    if length == 0:
        return 0.0 if errors == 0 else 1.0
    return errors / length


def _token_overlap(hypothesis: str, reference: str) -> Stats:
    hyp, ref = Counter(normalize(hypothesis)), Counter(normalize(reference))
    return (sum((hyp & ref).values()), sum(hyp.values()), sum(ref.values()))


def _f1(totals: Sequence[float]) -> float:
    overlap, n_hyp, n_ref = totals
    return 2 * overlap / (n_hyp + n_ref) if n_hyp + n_ref else 1.0


WER = Scorer(MetricId.WER, Direction.LOWER_IS_BETTER, _word_errors, _error_rate)
CER = Scorer(MetricId.CER, Direction.LOWER_IS_BETTER, _char_errors, _error_rate)
TOKEN_F1 = Scorer(MetricId.TOKEN_F1, Direction.HIGHER_IS_BETTER, _token_overlap, _f1)
