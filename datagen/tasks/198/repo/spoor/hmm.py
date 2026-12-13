"""Bigram hidden Markov model for part-of-speech tagging.

Every training sentence is padded with a boundary state at both ends, so the
model learns which tags open and which tags close a sentence. Transition and
emission counts are add-k smoothed; words are compared in lower case.
"""

import math
from collections import Counter, defaultdict
from typing import DefaultDict, Dict, List, Sequence, Set, Tuple

from spoor.corpus import parse_tagged_line

TaggedSentence = Sequence[Tuple[str, str]]


class TaggerError(Exception):
    """Base class for every error raised by the tagger."""


class UntrainedTaggerError(TaggerError):
    """Raised when the tagger must score words before it has learned any sentence."""


class UnknownTagError(TaggerError):
    """Raised when a tag that the tagger never learned is looked up."""

    def __init__(self, tag: str) -> None:
        super().__init__(f"unknown tag {tag!r}")
        self.tag = tag


class ReservedTagError(TaggerError):
    """Raised when a training sentence uses the boundary symbol as a tag."""


class HmmTagger:
    """Add-k smoothed bigram HMM over (word, tag) sentences."""

    BOUNDARY = "#"

    def __init__(self, k: float = 0.1) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        self._k = k
        self._transitions: DefaultDict[str, Counter] = defaultdict(Counter)
        self._emissions: DefaultDict[str, Counter] = defaultdict(Counter)
        self._vocab: Set[str] = set()

    @classmethod
    def from_tagged_text(cls, text: str, k: float = 0.1) -> "HmmTagger":
        """Build a tagger from lines of space-separated word/TAG tokens, one sentence per line."""
        tagger = cls(k=k)
        for line in text.splitlines():
            if line.strip():
                tagger.learn(parse_tagged_line(line))
        return tagger

    def learn(self, sentence: TaggedSentence) -> None:
        """Count the transitions (boundary at both ends) and the emissions of one tagged sentence."""
        if not sentence:
            raise ValueError("cannot learn an empty sentence")
        if any(tag == self.BOUNDARY for _, tag in sentence):
            raise ReservedTagError(f"{self.BOUNDARY!r} is reserved for sentence boundaries")
        prev = self.BOUNDARY
        for word, tag in sentence:
            word = word.lower()
            self._transitions[prev][tag] += 1
            self._emissions[tag][word] += 1
            self._vocab.add(word)
            prev = tag
        self._transitions[prev][self.BOUNDARY] += 1

    @property
    def tags(self) -> List[str]:
        """Learned tags in alphabetical order; the boundary is not a tag."""
        return sorted(self._emissions)

    def _check_state(self, state: str) -> None:
        if state != self.BOUNDARY and state not in self._emissions:
            raise UnknownTagError(state)

    def _log_transition(self, prev: str, tag: str) -> float:
        """Smoothed log P(tag | prev). Either side may be the boundary; other unknown states raise UnknownTagError."""
        self._check_state(prev)
        self._check_state(tag)
        row = self._transitions.get(prev, Counter())
        outcomes = len(self._emissions) + 1  # every tag plus the closing boundary
        return math.log((row[tag] + self._k) / (sum(row.values()) + self._k * outcomes))

    def _emission_logps(self, word: str) -> Dict[str, float]:
        """Smoothed log P(word | tag) for every learned tag; unseen words share one extra vocabulary slot.

        Raises UntrainedTaggerError when no sentence has been learned yet.
        """
        if not self._emissions:
            raise UntrainedTaggerError("the tagger has not learned any sentence")
        word = word.lower()
        slots = len(self._vocab) + 1
        return {
            tag: math.log((counts[word] + self._k) / (sum(counts.values()) + self._k * slots))
            for tag, counts in self._emissions.items()
        }

    def transition_prob(self, prev: str, tag: str) -> float:
        """Smoothed probability of moving from state prev to state tag."""
        return math.exp(self._log_transition(prev, tag))

    def sentence_logprob(self, words: Sequence[str]) -> float:
        """
        Computes the natural-log probability of a word sequence under the model, summed over every possible tagging of it (the forward algorithm). Each tagging is scored like a training sentence: the move out of the opening sentence boundary, every tag-to-tag move, every emission, and the final move into the closing boundary all count. Words are scored with the model's smoothed emission estimates, so unseen words are allowed. The computation stays in log space. Raises ValueError for an empty sequence, and the tagger's error for an untrained model if no sentence has been learned yet.

        Input-Output Arguments
        :param self: HmmTagger. The trained tagger providing the smoothed transition and emission estimates.
        :param words: Sequence[str]. The words of one sentence, in order.
        :return: float. The log probability of the sentence, marginalized over all taggings.
        """
        if not words:
            raise ValueError("cannot score an empty sentence")
        first = self._emission_logps(words[0])
        forward = {tag: self._log_transition(self.BOUNDARY, tag) + logp for tag, logp in first.items()}
        for word in words[1:]:
            step = {}
            for tag, emit in self._emission_logps(word).items():
                incoming = [score + self._log_transition(prev, tag) for prev, score in forward.items()]
                top = max(incoming)
                step[tag] = top + math.log(sum(math.exp(x - top) for x in incoming)) + emit
            forward = step
        closing = [score + self._log_transition(tag, self.BOUNDARY) for tag, score in forward.items()]
        top = max(closing)
        return top + math.log(sum(math.exp(x - top) for x in closing))

    def joint_logprob(self, words: Sequence[str], tags: Sequence[str]) -> float:
        """Log probability of the words together with one given tagging, boundaries included."""
        if not words or len(words) != len(tags):
            raise ValueError("words and tags must be non-empty and of equal length")
        total = 0.0
        prev = self.BOUNDARY
        for word, tag in zip(words, tags):
            emissions = self._emission_logps(word)
            if tag not in emissions:
                raise UnknownTagError(tag)
            total += self._log_transition(prev, tag) + emissions[tag]
            prev = tag
        return total + self._log_transition(prev, self.BOUNDARY)
