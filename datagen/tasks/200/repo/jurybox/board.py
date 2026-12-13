"""Leaderboard that compares several systems on one test set with named metrics."""

import itertools
import re
from typing import Callable, Dict, Iterable, List, Sequence, Tuple

from jurybox.metrics import char_error_rate, exact_match, token_f1, word_error_rate

Scorer = Callable[[Sequence[str], Sequence[str]], float]

# canonical name -> (corpus-level scorer, True when a higher score is better)
_BUILTIN_METRICS: Dict[str, Tuple[Scorer, bool]] = {
    "exact": (exact_match, True),
    "token_f1": (token_f1, True),
    "wer": (word_error_rate, False),
    "cer": (char_error_rate, False),
}

_BUILTIN_ALIASES: Dict[str, str] = {
    "em": "exact",
    "exact_match": "exact",
    "f1": "token_f1",
    "word_error_rate": "wer",
    "char_error_rate": "cer",
    "character_error_rate": "cer",
}


class UnknownMetricError(LookupError):
    """Raised when a name matches neither a registered metric nor one of its aliases."""

    def __init__(self, name: str) -> None:
        super().__init__(f"unknown metric {name!r}")
        self.name = name


def _normalize_name(name: str) -> str:
    """Lower-case a metric name and turn runs of spaces, dashes and underscores into one underscore."""
    return re.sub(r"[\s_\-]+", "_", name.strip().lower())


class Leaderboard:
    """Outputs of several systems on one test set, plus the metric registry used to compare them."""

    def __init__(self, references: Sequence[str]) -> None:
        if not references:
            raise ValueError("a leaderboard needs at least one reference segment")
        self._references: List[str] = list(references)
        self._outputs: Dict[str, List[str]] = {}
        self._metrics: Dict[str, Tuple[Scorer, bool]] = dict(_BUILTIN_METRICS)
        self._aliases: Dict[str, str] = dict(_BUILTIN_ALIASES)

    def __len__(self) -> int:
        return len(self._outputs)

    def __contains__(self, system: str) -> bool:
        return system in self._outputs

    def add_system(self, name: str, hypotheses: Sequence[str]) -> None:
        """Store one system's outputs, aligned segment by segment with the references."""
        if len(hypotheses) != len(self._references):
            raise ValueError(f"{name!r} has {len(hypotheses)} segments, expected {len(self._references)}")
        if name in self._outputs:
            raise ValueError(f"system {name!r} is already on the leaderboard")
        self._outputs[name] = list(hypotheses)

    def register(self, name: str, scorer: Scorer, higher_is_better: bool = True,
                 aliases: Iterable[str] = ()) -> str:
        """Add a corpus-level metric under its normalized name and aliases; returns the canonical name."""
        canonical = _normalize_name(name)
        if canonical in self._metrics or canonical in self._aliases:
            raise ValueError(f"metric name {name!r} is already taken")
        self._metrics[canonical] = (scorer, higher_is_better)
        for alias in aliases:
            self._aliases[_normalize_name(alias)] = canonical
        return canonical

    def _lookup(self, name: str) -> Tuple[str, Scorer, bool]:
        """Resolve a metric name or alias (case and separators ignored) to
        (canonical name, scorer, higher_is_better); unknown names raise UnknownMetricError."""
        key = _normalize_name(name)
        key = self._aliases.get(key, key)
        if key not in self._metrics:
            raise UnknownMetricError(name)
        scorer, higher_is_better = self._metrics[key]
        return key, scorer, higher_is_better

    def metric_agreement(self, metrics: Sequence[str]) -> Dict[Tuple[str, str], float]:
        """
        Measures how often pairs of metrics agree on which of two systems is better. Every requested name is resolved through the leaderboard's metric registry, so aliases and differently written names of the same metric count once, and results are keyed by canonical names. Each metric gives every system one corpus-level score, oriented so that a better system always has the higher value, also for metrics where lower is better. For each pair of distinct metrics, the result is the share of system pairs that both metrics order the same way; a system pair tied under either metric counts as a disagreement. Unknown names raise the registry's error. Raises ValueError if fewer than two distinct metrics or fewer than two systems are available.

        Input-Output Arguments
        :param self: Leaderboard. The leaderboard holding the references, the system outputs and the metric registry.
        :param metrics: Sequence[str]. Metric names or aliases to compare.
        :return: Dict[Tuple[str, str], float]. Maps every pair of canonical metric names, written in alphabetical order, to the share of system pairs on which the two metrics agree.
        """
        oriented_by = {}
        for name in metrics:
            canonical, scorer, higher_is_better = self._lookup(name)
            oriented_by[canonical] = (scorer, 1.0 if higher_is_better else -1.0)
        systems = sorted(self._outputs)
        if len(oriented_by) < 2 or len(systems) < 2:
            raise ValueError("need at least two distinct metrics and two systems")
        scores = {
            canonical: {system: sign * scorer(self._outputs[system], self._references) for system in systems}
            for canonical, (scorer, sign) in oriented_by.items()
        }
        system_pairs = list(itertools.combinations(systems, 2))
        agreement = {}
        for first, second in itertools.combinations(sorted(scores), 2):
            a, b = scores[first], scores[second]
            same = sum(1 for x, y in system_pairs if (a[x] - a[y]) * (b[x] - b[y]) > 0)
            agreement[(first, second)] = same / len(system_pairs)
        return agreement

    def ranking(self, metric: str) -> List[Tuple[str, float]]:
        """Systems with their corpus scores under one metric, best first (ties by name)."""
        _, scorer, higher_is_better = self._lookup(metric)
        scored = [(name, scorer(hyps, self._references)) for name, hyps in self._outputs.items()]
        sign = -1.0 if higher_is_better else 1.0
        return sorted(scored, key=lambda item: (sign * item[1], item[0]))

    def scores_table(self, metrics: Sequence[str]) -> Dict[str, Dict[str, float]]:
        """Corpus score of every system under each metric, keyed by canonical metric name."""
        table: Dict[str, Dict[str, float]] = {}
        for metric in metrics:
            canonical, scorer, _ = self._lookup(metric)
            table[canonical] = {name: scorer(hyps, self._references)
                                for name, hyps in sorted(self._outputs.items())}
        return table
