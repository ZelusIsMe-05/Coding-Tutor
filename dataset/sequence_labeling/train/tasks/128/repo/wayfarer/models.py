"""Scoring models for tag sequences: the scorer interface and two implementations."""

import math
from abc import ABC, abstractmethod
from collections import Counter
from typing import Dict, Mapping, Optional, Sequence, Tuple

from wayfarer.lexicon import word_key


class SequenceScorer(ABC):
    """Log-space scores for tagging (higher is better); decoders only use this interface."""

    @property
    @abstractmethod
    def tagset(self) -> Tuple[str, ...]:
        """Every tag the scorer knows, in the scorer's fixed order."""

    @abstractmethod
    def transition_score(self, prev: Optional[str], tag: str) -> float:
        """Log score of `tag` following `prev`; `prev` is None at the start of a sentence."""

    @abstractmethod
    def emission_score(self, tag: str, word: str) -> float:
        """Log score of `tag` producing `word`."""


class TableScorer(SequenceScorer):
    """Scores read from explicit tables; any missing entry scores `floor`."""

    def __init__(
        self,
        tagset: Sequence[str],
        start: Mapping[str, float],
        transitions: Mapping[Tuple[str, str], float],
        emissions: Mapping[Tuple[str, str], float],
        floor: float = -20.0,
    ) -> None:
        if not tagset:
            raise ValueError("a scorer needs at least one tag")
        self._tagset = tuple(tagset)
        self._start = dict(start)
        self._transitions = dict(transitions)
        self._emissions = dict(emissions)
        self.floor = floor

    @property
    def tagset(self) -> Tuple[str, ...]:
        return self._tagset

    def transition_score(self, prev: Optional[str], tag: str) -> float:
        if prev is None:
            return self._start.get(tag, self.floor)
        return self._transitions.get((prev, tag), self.floor)

    def emission_score(self, tag: str, word: str) -> float:
        return self._emissions.get((tag, word), self.floor)


class CountHmm(SequenceScorer):
    """Bigram HMM estimated from tagged sentences with add-k smoothing.

    Words are looked up by `word_key`; unseen words share one extra vocabulary slot.
    """

    def __init__(self, k: float = 0.5) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self._tags: Dict[str, None] = {}  # insertion-ordered set of tags
        self._starts: Counter = Counter()
        self._bigrams: Counter = Counter()
        self._outgoing: Counter = Counter()
        self._emissions: Counter = Counter()
        self._tag_totals: Counter = Counter()
        self._vocabulary: set = set()
        self._sentences = 0

    def observe(self, sentence: Sequence[Tuple[str, str]]) -> None:
        """Count the (word, tag) pairs of one tagged sentence."""
        prev = None
        for word, tag in sentence:
            key = word_key(word)
            self._tags.setdefault(tag, None)
            self._vocabulary.add(key)
            self._emissions[(tag, key)] += 1
            self._tag_totals[tag] += 1
            if prev is None:
                self._starts[tag] += 1
            else:
                self._bigrams[(prev, tag)] += 1
                self._outgoing[prev] += 1
            prev = tag
        if sentence:
            self._sentences += 1

    @property
    def tagset(self) -> Tuple[str, ...]:
        return tuple(self._tags)

    def transition_score(self, prev: Optional[str], tag: str) -> float:
        n_tags = len(self._tags)
        if prev is None:
            return math.log((self._starts[tag] + self.k) / (self._sentences + self.k * n_tags))
        return math.log((self._bigrams[(prev, tag)] + self.k) / (self._outgoing[prev] + self.k * n_tags))

    def emission_score(self, tag: str, word: str) -> float:
        slots = len(self._vocabulary) + 1
        count = self._emissions[(tag, word_key(word))]
        return math.log((count + self.k) / (self._tag_totals[tag] + self.k * slots))
