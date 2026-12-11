"""ROUGE-N against one or more reference summaries."""

import re
from collections import Counter
from typing import NamedTuple, Sequence

from gistscore.errors import MismatchedCorpusError, ShortReferenceError

_TOKEN = re.compile(r"[a-z0-9]+")


class Overlap(NamedTuple):
    """ROUGE scores in the order ROUGE reports them: recall, precision, f_beta."""

    recall: float
    precision: float
    f_beta: float


class RougeN:
    """ROUGE-N scorer with a configurable n-gram order and F-score beta."""

    def __init__(self, n: int = 2, beta: float = 1.0) -> None:
        if n < 1:
            raise ValueError("n must be at least 1")
        if beta <= 0:
            raise ValueError("beta must be positive")
        self._n = n
        self._beta = beta

    def _grams(self, text: str) -> Counter:
        """Count the n-grams of lower-cased alphanumeric tokens (empty if the text is shorter than n)."""
        tokens = _TOKEN.findall(text.lower())
        return Counter(tuple(tokens[i:i + self._n]) for i in range(len(tokens) - self._n + 1))

    def score(self, candidate: str, references: Sequence[str]) -> Overlap:
        """
        Scores a candidate summary against one or more references with ROUGE-N and keeps the result for the reference that gives the highest F-score (the earliest such reference on ties). N-gram matches are clipped, so a candidate n-gram counts at most as often as it occurs in the reference. Precision is relative to the candidate's n-grams (0.0 when the candidate has none), recall is relative to the reference's n-grams, and the F-score weights recall by the scorer's beta; it is 0.0 when precision and recall are both zero. An empty list of references raises ValueError, while a reference too short to contain a single n-gram is reported with the project's dedicated error, which carries that reference's position.

        Input-Output Arguments
        :param self: RougeN. The scorer, which knows the n-gram order, the tokenization and beta.
        :param candidate: str. The system summary to evaluate.
        :param references: Sequence[str]. The human reference summaries.
        :return: Overlap. The scores against the best-matching reference.
        """
        if not references:
            raise ValueError("at least one reference is required")
        cand = self._grams(candidate)
        cand_total = sum(cand.values())
        beta_sq = self._beta ** 2
        best = None
        for position, reference in enumerate(references):
            ref = self._grams(reference)
            if not ref:
                raise ShortReferenceError(position)
            hits = sum((cand & ref).values())
            precision = hits / cand_total if cand_total else 0.0
            recall = hits / sum(ref.values())
            if precision + recall == 0:
                f_beta = 0.0
            else:
                f_beta = (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)
            if best is None or f_beta > best.f_beta:
                best = Overlap(recall, precision, f_beta)
        return best

    def score_corpus(self, candidates: Sequence[str], reference_sets: Sequence[Sequence[str]]) -> Overlap:
        """Macro-average the per-summary scores over a corpus."""
        if len(candidates) != len(reference_sets):
            raise MismatchedCorpusError(len(candidates), len(reference_sets))
        if not candidates:
            return Overlap(0.0, 0.0, 0.0)
        scores = [self.score(c, refs) for c, refs in zip(candidates, reference_sets)]
        return Overlap(*(sum(column) / len(scores) for column in zip(*scores)))
