"""Multinomial Naive Bayes over bag-of-words features."""

import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

from naivete.labels import LabelEncoder
from naivete.tokens import bag_of_words


class NaiveBayesModel:
    """Multinomial Naive Bayes classifier.

    NaiveBayesModel(encoder, priors, likelihoods, unseen): for label index i, priors[i] is the
    natural-log prior, likelihoods[i] maps token -> natural-log likelihood, and unseen[i] is the
    natural-log likelihood used for a token missing from likelihoods[i].
    """

    def __init__(self, encoder: LabelEncoder, priors: Sequence[float],
                 likelihoods: Sequence[Dict[str, float]], unseen: Sequence[float]) -> None:
        if not len(priors) == len(likelihoods) == len(unseen) == len(encoder):
            raise ValueError("expected one prior, likelihood table and unseen score per label")
        self.encoder = encoder
        self.priors = [float(p) for p in priors]
        self.likelihoods = [dict(table) for table in likelihoods]
        self.unseen = [float(u) for u in unseen]

    def log_prior(self, label: str) -> float:
        """Return the natural-log prior of a label."""
        return self.priors[self.encoder.encode(label)]

    def log_likelihood(self, label: str, token: str) -> float:
        """Return the natural-log likelihood of a token under a label."""
        index = self.encoder.encode(label)
        return self.likelihoods[index].get(token, self.unseen[index])

    def joint_scores(self, text: str) -> Dict[str, float]:
        """Map every label to its log prior plus the summed log likelihoods of the text's tokens."""
        bag = bag_of_words(text)
        scores: Dict[str, float] = {}
        for index, label in enumerate(self.encoder.labels()):
            table, fallback = self.likelihoods[index], self.unseen[index]
            total = self.priors[index]
            for token, count in bag.items():
                total += count * table.get(token, fallback)
            scores[label] = total
        return scores

    def predict(self, text: str) -> str:
        """Return the best-scoring label; ties go to the label with the lowest index."""
        scores = self.joint_scores(text)
        best = max(range(len(self.encoder)), key=lambda i: (scores[self.encoder.decode(i)], -i))
        return self.encoder.decode(best)


def train_naive_bayes(examples: Iterable[Tuple[str, str]], alpha: float = 1.0) -> NaiveBayesModel:
    """Fit a model on (text, label) pairs with add-alpha smoothing over the training vocabulary."""
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    examples = list(examples)
    if not examples:
        raise ValueError("no training examples")
    encoder = LabelEncoder.fit(label for _, label in examples)
    doc_counts = Counter(label for _, label in examples)
    token_counts: List[Counter] = [Counter() for _ in range(len(encoder))]
    for text, label in examples:
        token_counts[encoder.encode(label)].update(bag_of_words(text))
    vocabulary = set().union(*token_counts)
    priors, likelihoods, unseen = [], [], []
    for index, label in enumerate(encoder.labels()):
        priors.append(math.log(doc_counts[label] / len(examples)))
        denominator = sum(token_counts[index].values()) + alpha * (len(vocabulary) + 1)
        likelihoods.append({tok: math.log((token_counts[index][tok] + alpha) / denominator)
                            for tok in vocabulary})
        unseen.append(math.log(alpha / denominator))
    return NaiveBayesModel(encoder, priors, likelihoods, unseen)
