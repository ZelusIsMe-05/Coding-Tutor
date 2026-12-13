"""Multinomial Naive Bayes whose raw counts can be saved to and merged from JSON."""

import json
import math
from collections import Counter
from typing import Dict, Iterable

from cubby.errors import EmptyModelError, UnknownLabelError

_SNAPSHOT_KIND = "cubby.nb-counts/2"


class CountingBayes:
    """Naive Bayes text classifier that keeps document and token counts per label."""

    def __init__(self, labels: Iterable[str], alpha: float = 1.0) -> None:
        self._alpha = alpha
        self._doc_counts: Counter = Counter()
        self._token_counts: Dict[str, Counter] = {label: Counter() for label in labels}
        if not self._token_counts:
            raise ValueError("a classifier needs at least one label")

    def observe(self, tokens: Iterable[str], label: str) -> None:
        """Count one training document, given as tokens, under its label."""
        if label not in self._token_counts:
            raise UnknownLabelError([label])
        self._doc_counts[label] += 1
        self._token_counts[label].update(tokens)

    def document_count(self, label: str) -> int:
        """Number of training documents seen for a label."""
        return self._doc_counts[label]

    def token_count(self, label: str, token: str) -> int:
        """How often a token occurred in the training documents of a label."""
        return self._token_counts[label][token]

    def to_json(self) -> str:
        """Serialize the raw counts as a snapshot that another classifier can merge."""
        return json.dumps({
            "kind": _SNAPSHOT_KIND,
            "docs": dict(self._doc_counts),
            "tokens": {label: dict(counts) for label, counts in self._token_counts.items()},
        }, sort_keys=True)

    def merge_snapshot(self, payload: str) -> int:
        """
        Merges the counts stored in a JSON snapshot, as written by another classifier of this kind, into this classifier. Document counts and per-label token counts are added to the existing ones; labels this classifier knows but the snapshot does not mention keep their counts. The payload must decode to a JSON object that carries the snapshot kind tag this classifier writes; anything else is rejected with ValueError. If the snapshot mentions any label (in its document counts or its token counts, even with no documents) that this classifier was not built with, the project's unknown-label error is raised listing those labels, and nothing is merged.

        Input-Output Arguments
        :param self: CountingBayes. The classifier that receives the counts.
        :param payload: str. The JSON text of the snapshot.
        :return: int. The number of documents the snapshot added.
        """
        data = json.loads(payload)
        if not isinstance(data, dict) or data.get("kind") != _SNAPSHOT_KIND:
            raise ValueError("payload is not a CountingBayes snapshot")
        docs = data.get("docs", {})
        tokens = data.get("tokens", {})
        unknown = (set(docs) | set(tokens)) - set(self._token_counts)
        if unknown:
            raise UnknownLabelError(unknown)
        for label, count in docs.items():
            self._doc_counts[label] += count
        for label, counts in tokens.items():
            self._token_counts[label].update(counts)
        return sum(docs.values())

    def log_scores(self, tokens: Iterable[str]) -> Dict[str, float]:
        """Unnormalized log posterior of every label, with add-alpha smoothing."""
        total_docs = sum(self._doc_counts.values())
        if total_docs == 0:
            raise EmptyModelError("no training documents")
        tokens = list(tokens)
        vocab = set().union(*self._token_counts.values())
        scores = {}
        for label, counts in self._token_counts.items():
            prior = (self._doc_counts[label] + 1) / (total_docs + len(self._token_counts))
            denom = sum(counts.values()) + self._alpha * (len(vocab) + 1)
            scores[label] = math.log(prior) + sum(math.log((counts[t] + self._alpha) / denom) for t in tokens)
        return scores

    def predict(self, tokens: Iterable[str]) -> str:
        """Most probable label for the tokens; ties go to the label declared first."""
        scores = self.log_scores(tokens)
        return max(scores, key=scores.get)
