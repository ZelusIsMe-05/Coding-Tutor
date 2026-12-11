"""Metric score types, the metric registry and leaderboard helpers."""

from functools import total_ordering
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Type


class UnknownMetric(KeyError):
    """Raised when a metric name is not in the registry."""


@total_ordering
class MetricScore:
    """A metric value that compares by quality: ``a < b`` means ``a`` is worse than ``b``.

    Values are compared at the metric's reported precision, so two scores that
    would be printed identically are equal.
    """

    higher_is_better = True
    decimals = 2

    def __init__(self, value: float) -> None:
        self.value = float(value)

    def _key(self) -> float:
        rounded = round(self.value, self.decimals)
        return rounded if self.higher_is_better else -rounded

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self._key() == other._key()

    def __lt__(self, other: "MetricScore") -> bool:
        if type(other) is not type(self):
            return NotImplemented
        return self._key() < other._key()

    def __hash__(self) -> int:
        return hash((type(self).__name__, self._key()))

    def __add__(self, other: "MetricScore") -> "MetricScore":
        if type(other) is not type(self):
            return NotImplemented
        return type(self)(self.value + other.value)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.value:.{self.decimals}f})"


class Bleu(MetricScore):
    """Corpus BLEU on a 0-100 scale, reported with one decimal."""

    decimals = 1


class ChrF(MetricScore):
    """chrF on a 0-100 scale, reported with one decimal."""

    decimals = 1


class ErrorRate(MetricScore):
    """WER or CER as a fraction; lower is better, reported with three decimals."""

    higher_is_better = False
    decimals = 3


class SpanF1(MetricScore):
    """Span-level F1 as a fraction, reported with three decimals."""

    decimals = 3


_REGISTRY: Dict[str, Type[MetricScore]] = {
    "bleu": Bleu,
    "chrf": ChrF,
    "wer": ErrorRate,
    "cer": ErrorRate,
    "span_f1": SpanF1,
}

_ALIASES: Dict[str, str] = {
    "sacrebleu": "bleu",
    "chrf++": "chrf",
    "word_error_rate": "wer",
    "char_error_rate": "cer",
    "f1": "span_f1",
    "entity_f1": "span_f1",
}


def score_type(name: str) -> Type[MetricScore]:
    """Resolve a metric name or alias (case-insensitive, '-' and ' ' read as '_') to its score class.

    Instances of the returned class compare by quality whatever the metric's direction
    (a < b means a is worse) and at the metric's reported precision. Unknown names raise UnknownMetric.
    """
    key = name.strip().lower().replace("-", "_").replace(" ", "_")
    key = _ALIASES.get(key, key)
    try:
        return _REGISTRY[key]
    except KeyError:
        raise UnknownMetric(name) from None


def standings(metric: str, results: Mapping[str, float], top: Optional[int] = None) -> List[Tuple[int, str, float]]:
    """
    Ranks systems by their score on one metric, best first. The metric name is resolved through the project's metric registry, so aliases and other spellings of a metric are accepted and an unknown name raises the registry's error. Systems are ordered by quality rather than by raw value: for lower-is-better metrics the smallest value comes first, and two systems whose scores are equal at the metric's reported precision are tied. Tied systems share a rank (competition ranking, for example 1, 1, 3) and are listed alphabetically. When top is given, only systems whose rank is at most top are kept, so every system tied at the cut-off stays. A top below 1 raises ValueError. The raw values are returned unchanged.

    Input-Output Arguments
    :param metric: str. Name or alias of the metric the values were measured with.
    :param results: Mapping[str, float]. Raw metric value of each system, keyed by system name.
    :param top: Optional[int], optional. Highest rank to keep; None keeps every system. Defaults to None.
    :return: List[Tuple[int, str, float]]. (rank, system, raw value) triples, best first.
    """
    score_cls = score_type(metric)
    if top is not None and top < 1:
        raise ValueError(f"top must be at least 1, got {top}")
    entries = sorted(results.items())
    entries.sort(key=lambda item: score_cls(item[1]), reverse=True)
    rows: List[Tuple[int, str, float]] = []
    previous = None
    for position, (system, value) in enumerate(entries, start=1):
        current = score_cls(value)
        rank = rows[-1][0] if previous is not None and current == previous else position
        rows.append((rank, system, value))
        previous = current
    if top is not None:
        rows = [row for row in rows if row[0] <= top]
    return rows


def average(scores: Sequence[MetricScore]) -> MetricScore:
    """Mean of several scores of one metric, e.g. over bootstrap resamples."""
    if not scores:
        raise ValueError("cannot average an empty list of scores")
    total = sum(scores[1:], scores[0])
    return type(total)(total.value / len(scores))


def format_standings(rows: Sequence[Tuple[int, str, float]], decimals: int = 2) -> str:
    """Render standings rows as aligned 'rank  system  value' lines."""
    if not rows:
        return ""
    width = max(len(system) for _, system, _ in rows)
    return "\n".join(f"{rank:>3}  {system:<{width}}  {value:.{decimals}f}" for rank, system, value in rows)
