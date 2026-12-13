"""Multinomial Naive Bayes over bag-of-words feature counts."""

import math
from collections import Counter
from typing import Dict, List, Mapping, Sequence


class MultinomialNB:
    """Multinomial Naive Bayes classifier with additive (Laplace) smoothing."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0:
            raise ValueError("alpha must be positive")
        self.alpha = alpha
        self._doc_counts: Counter = Counter()
        self._feature_counts: Dict[str, Counter] = {}
        self._vocabulary: set = set()

    def fit(self, documents: Sequence[Mapping[str, int]], labels: Sequence[str]) -> "MultinomialNB":
        """Add labeled feature-count documents to the model and return the model itself."""
        if len(documents) != len(labels):
            raise ValueError("documents and labels must have the same length")
        if not documents:
            raise ValueError("cannot fit on an empty training set")
        for features, label in zip(documents, labels):
            self._doc_counts[label] += 1
            bucket = self._feature_counts.setdefault(label, Counter())
            for feature, count in features.items():
                bucket[feature] += count
                self._vocabulary.add(feature)
        return self

    @property
    def labels(self) -> List[str]:
        """Every label seen in training, sorted alphabetically."""
        return sorted(self._doc_counts)

    def log_prior(self, label: str) -> float:
        """Natural log of the share of training documents that carry the label."""
        return math.log(self._doc_counts[label] / sum(self._doc_counts.values()))

    def log_likelihood(self, feature: str, label: str) -> float:
        """Smoothed log probability of one occurrence of the feature under the label."""
        counts = self._feature_counts[label]
        total = sum(counts.values())
        return math.log((counts[feature] + self.alpha) / (total + self.alpha * len(self._vocabulary)))

    def joint_log_likelihood(self, features: Mapping[str, int]) -> Dict[str, float]:
        """Unnormalized log score of every label; features never seen in training are ignored."""
        if not self._doc_counts:
            raise ValueError("the model has not been fitted")
        scores = {}
        for label in self.labels:
            score = self.log_prior(label)
            for feature, count in features.items():
                if feature in self._vocabulary:
                    score += count * self.log_likelihood(feature, label)
            scores[label] = score
        return scores

    def posterior(self, features: Mapping[str, int]) -> Dict[str, float]:
        """Posterior probability of every label given the feature counts; the values sum to 1."""
        joint = self.joint_log_likelihood(features)
        peak = max(joint.values())
        weights = {label: math.exp(score - peak) for label, score in joint.items()}
        total = sum(weights.values())
        return {label: weight / total for label, weight in weights.items()}
