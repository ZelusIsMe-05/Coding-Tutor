"""Name-based lookup of the metrics plumbline knows."""

from typing import Dict, List, Union

from plumbline.measures import CER, TOKEN_F1, WER, MetricId, Scorer


class UnknownMetricError(LookupError):
    """Raised when a name does not resolve to any registered metric."""


_SCORERS: Dict[MetricId, Scorer] = {scorer.metric: scorer for scorer in (WER, CER, TOKEN_F1)}

_ALIASES: Dict[str, MetricId] = {
    "word_error_rate": MetricId.WER,
    "char_error_rate": MetricId.CER,
    "character_error_rate": MetricId.CER,
    "f1": MetricId.TOKEN_F1,
    "bag_f1": MetricId.TOKEN_F1,
}


def _canonical(name: str) -> str:
    """'Word-Error Rate' -> 'word_error_rate'."""
    return "_".join(name.lower().replace("-", " ").replace("_", " ").split())


def lookup_scorer(name: Union[str, MetricId]) -> Scorer:
    """Resolve a MetricId, a canonical metric name ('wer') or an alias ('Word-Error-Rate', 'f1') to its Scorer.

    Names ignore case, and '-', '_' and spaces are interchangeable. Raises UnknownMetricError otherwise.
    The Scorer carries its ``metric`` id, per-sentence ``stats`` and the final ``finish`` formula.
    """
    if isinstance(name, MetricId):
        return _SCORERS[name]
    key = _canonical(name)
    try:
        return _SCORERS[MetricId(key)]
    except ValueError:
        pass
    if key in _ALIASES:
        return _SCORERS[_ALIASES[key]]
    raise UnknownMetricError(f"no metric is registered under {name!r}")


def register_alias(alias: str, metric: MetricId) -> None:
    """Make another spelling resolve to an existing metric."""
    _ALIASES[_canonical(alias)] = metric


def available() -> List[str]:
    """Canonical names of every registered metric, sorted."""
    return sorted(metric.value for metric in _SCORERS)
