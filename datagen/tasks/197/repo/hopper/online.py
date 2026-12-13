"""Naive Bayes text classifier that learns one labelled document at a time.

Built for interactive labelling sessions: every learned document is kept in a
training log, so that an annotator's latest decisions can be taken back.
"""

import math
from collections import Counter
from typing import Dict, Iterable, List, Set, Tuple

from hopper.tokens import bag_of_words


class IncrementalBayes:
    """Multinomial Naive Bayes with add-alpha smoothing over bag-of-words counts."""

    def __init__(self, alpha: float = 0.5) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self._alpha = alpha
        # label -> Counter of term occurrences over that label's documents
        self._counts: Dict[str, Counter] = {}
        # one (label, bag of words) entry per learned document, oldest first
        self._log: List[Tuple[str, Counter]] = []

    def __len__(self) -> int:
        return len(self._log)

    @property
    def labels(self) -> List[str]:
        """Labels known to the classifier, in alphabetical order."""
        return sorted(self._counts)

    @property
    def vocabulary(self) -> Set[str]:
        """Every term counted under at least one label."""
        return {term for counts in self._counts.values() for term in counts}

    def doc_counts(self) -> Dict[str, int]:
        """Number of learned documents per label."""
        return dict(Counter(label for label, _ in self._log))

    def learn(self, text: str, label: str) -> None:
        """Count one labelled document and append it to the training log."""
        bag = bag_of_words(text)
        self._log.append((label, bag))
        self._counts.setdefault(label, Counter()).update(bag)

    def learn_many(self, examples: Iterable[Tuple[str, str]]) -> None:
        """Learn (text, label) pairs in the given order."""
        for text, label in examples:
            self.learn(text, label)

    def log_scores(self, text: str) -> Dict[str, float]:
        """Unnormalized log posterior of every label; terms outside the vocabulary are skipped."""
        if not self._log:
            raise ValueError("no document has been learned yet")
        vocab = self.vocabulary
        bag = {term: n for term, n in bag_of_words(text).items() if term in vocab}
        docs = self.doc_counts()
        scores = {}
        for label in self.labels:
            counts = self._counts[label]
            denom = sum(counts.values()) + self._alpha * len(vocab)
            score = math.log(docs[label] / len(self._log))
            for term, n in bag.items():
                score += n * math.log((counts[term] + self._alpha) / denom)
            scores[label] = score
        return scores

    def predict(self, text: str) -> str:
        """Best-scoring label; ties go to the alphabetically first label."""
        scores = self.log_scores(text)
        return min(scores, key=lambda label: (-scores[label], label))

    def retract(self, n: int = 1) -> List[str]:
        """
        Takes back the most recently learned documents, as if the classifier had never seen them. Documents are undone newest first. The term occurrences of each undone document are removed from its label; a term whose count drops to zero is forgotten, so it no longer belongs to the vocabulary. A label disappears only when none of its documents remain learned: a remaining document without any countable term still keeps its label alive. Raises ValueError, without changing anything, if n is smaller than 1 or larger than the number of learned documents.

        Input-Output Arguments
        :param self: IncrementalBayes. The classifier, holding the per-label term counts and the log of learned documents.
        :param n: int, optional. How many of the latest documents to take back. Defaults to 1.
        :return: List[str]. The labels of the retracted documents, newest first.
        """
        if n < 1 or n > len(self._log):
            raise ValueError(f"can only retract between 1 and {len(self._log)} documents")
        retracted = [self._log.pop() for _ in range(n)]
        for label, bag in retracted:
            counts = self._counts[label]
            counts.subtract(bag)
            self._counts[label] = Counter({term: c for term, c in counts.items() if c > 0})
        still_learned = {label for label, _ in self._log}
        self._counts = {label: counts for label, counts in self._counts.items() if label in still_learned}
        return [label for label, _ in retracted]

    def most_indicative(self, label: str, k: int = 3) -> List[str]:
        """The k terms with the largest share of their occurrences under label, best first."""
        if label not in self._counts:
            raise KeyError(label)
        totals: Counter = Counter()
        for counts in self._counts.values():
            totals.update(counts)
        own = self._counts[label]
        share = {term: own[term] / totals[term] for term in own}
        return sorted(share, key=lambda term: (-share[term], -own[term], term))[:k]

    def summary(self) -> Dict[str, Tuple[int, int]]:
        """Per label: (number of learned documents, number of counted term occurrences)."""
        docs = self.doc_counts()
        return {label: (docs.get(label, 0), sum(self._counts[label].values())) for label in self.labels}
