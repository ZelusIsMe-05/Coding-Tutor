"""Character n-gram F-score for comparing system translations with references."""

from collections import Counter
from typing import Dict, List, Mapping, Sequence, Tuple

_BETA = 2.0
_METRIC_NAME = "chrF"
_DEFAULT_ORDER = 6


def recall_weighted_f(precision: float, recall: float) -> float:
    """F-beta combination with beta = 2, so recall weighs twice as much as precision.

    Returns 0.0 when precision and recall are both zero.
    """
    if precision <= 0.0 and recall <= 0.0:
        return 0.0
    beta_sq = _BETA * _BETA
    return (1.0 + beta_sq) * precision * recall / (beta_sq * precision + recall)


class CharGramScorer:
    """Scores system output against references with character n-gram statistics."""

    def __init__(self, max_order: int = _DEFAULT_ORDER) -> None:
        if max_order < 1:
            raise ValueError("max_order must be at least 1")
        self._max_order = max_order

    @classmethod
    def from_signature(cls, signature: str) -> "CharGramScorer":
        """Build a scorer from a metric signature such as 'chrF|nc:4' (nc = highest n-gram order)."""
        name, _, rest = signature.partition("|")
        if name != _METRIC_NAME:
            raise ValueError(f"not a {_METRIC_NAME} signature: {signature!r}")
        fields: Dict[str, str] = {}
        for part in filter(None, rest.split("|")):
            key, sep, value = part.partition(":")
            if not sep:
                raise ValueError(f"bad signature field {part!r}")
            fields[key] = value
        return cls(max_order=int(fields.get("nc", _DEFAULT_ORDER)))

    @property
    def signature(self) -> str:
        """The signature that from_signature turns back into an equivalent scorer."""
        return f"{_METRIC_NAME}|nc:{self._max_order}"

    @staticmethod
    def _char_ngrams(text: str, order: int) -> Counter:
        """Count the character n-grams of one order, after deleting all whitespace from text."""
        chars = "".join(text.split())
        return Counter(chars[i:i + order] for i in range(len(chars) - order + 1))

    def sentence_score(self, hypothesis: str, reference: str) -> float:
        """Score of one hypothesis on the same 0-100 scale as a whole test set."""
        return self.pooled_score([hypothesis], [reference])

    def pooled_score(self, hypotheses: Sequence[str], references: Sequence[str]) -> float:
        """
        Scores a whole test set at once by pooling character n-gram statistics over all segments before computing any ratio, so it is not the mean of the segment scores. For every n-gram order from 1 up to the scorer's highest order, the matched n-grams (clipped by their count in the reference) and the n-gram totals of both sides are summed over the segments; whitespace never takes part in an n-gram. Each order then gives a precision and a recall, 0.0 for an order without any n-grams on that side, and every order weighs the same when precision and recall are averaged. The averages are combined with the module's F-measure and scaled to 0-100. ValueError is raised for an empty test set or when the two sequences have different lengths.

        Input-Output Arguments
        :param self: CharGramScorer. The scorer, which fixes the highest n-gram order.
        :param hypotheses: Sequence[str]. The system outputs, one per segment.
        :param references: Sequence[str]. The reference translations, aligned with hypotheses.
        :return: float. The pooled score between 0.0 and 100.0.
        """
        if len(hypotheses) != len(references):
            raise ValueError("hypotheses and references differ in length")
        if not hypotheses:
            raise ValueError("cannot score an empty test set")
        matched = [0] * self._max_order
        hyp_total = [0] * self._max_order
        ref_total = [0] * self._max_order
        for hypothesis, reference in zip(hypotheses, references):
            for i in range(self._max_order):
                hyp_grams = self._char_ngrams(hypothesis, i + 1)
                ref_grams = self._char_ngrams(reference, i + 1)
                matched[i] += sum((hyp_grams & ref_grams).values())
                hyp_total[i] += sum(hyp_grams.values())
                ref_total[i] += sum(ref_grams.values())
        precision = sum(m / t if t else 0.0 for m, t in zip(matched, hyp_total)) / self._max_order
        recall = sum(m / t if t else 0.0 for m, t in zip(matched, ref_total)) / self._max_order
        return 100.0 * recall_weighted_f(precision, recall)

    def rank_systems(
        self, outputs: Mapping[str, Sequence[str]], references: Sequence[str]
    ) -> List[Tuple[str, float]]:
        """Pooled scores of several systems on the same references, best first."""
        scores = [(name, self.pooled_score(hyps, references)) for name, hyps in outputs.items()]
        return sorted(scores, key=lambda item: (-item[1], item[0]))

    def __repr__(self) -> str:
        return f"CharGramScorer({self.signature!r})"


def format_score(value: float, digits: int = 2) -> str:
    """Render a score the way result tables print it, e.g. '57.14'."""
    return f"{value:.{digits}f}"


def score_table(rows: Sequence[Tuple[str, float]]) -> str:
    """Two-column plain-text table of (system, score) rows."""
    width = max((len(name) for name, _ in rows), default=6)
    lines = [f"{'system':<{width}}  score"]
    lines.extend(f"{name:<{width}}  {format_score(score):>6}" for name, score in rows)
    return "\n".join(lines)
