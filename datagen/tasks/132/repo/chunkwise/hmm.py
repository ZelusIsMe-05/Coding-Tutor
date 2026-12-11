"""First-order hidden Markov model part-of-speech tagger.

Counts are kept raw and turned into add-k smoothed log probabilities on demand,
so a tagger can keep learning from new sentences after it has been used.
"""

import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Set, Tuple

START = "<s>"
END = "</s>"

TaggedSentence = Sequence[Tuple[str, str]]


class TaggerError(Exception):
    """Base class for every error raised by the tagger."""


class MalformedSentenceError(TaggerError):
    """Raised when a training item is not a (word, tag) pair of non-empty strings."""

    def __init__(self, position: int, item: object) -> None:
        super().__init__(f"item {position} is not a (word, tag) pair: {item!r}")
        self.position = position
        self.item = item


class UntrainedTaggerError(TaggerError):
    """Raised when probabilities or decoding are requested before any training sentence."""


class UnknownTagError(TaggerError, KeyError):
    """Raised when a tag that never occurred in training is requested."""

    def __init__(self, tag: str) -> None:
        super().__init__(tag)
        self.tag = tag


def _check_pair(position: int, item: object) -> Tuple[str, str]:
    """Return the (word, tag) pair of a sentence item or raise MalformedSentenceError."""
    if not (isinstance(item, tuple) and len(item) == 2):
        raise MalformedSentenceError(position, item)
    word, tag = item
    if not (isinstance(word, str) and isinstance(tag, str) and word and tag):
        raise MalformedSentenceError(position, item)
    return word, tag


class HmmTagger:
    """Bigram HMM tagger trained from (word, tag) sentences and decoded with Viterbi."""

    def __init__(self, k: float = 0.1, lowercase: bool = True) -> None:
        if k <= 0:
            raise ValueError("k must be positive")
        self.k = k
        self.lowercase = lowercase
        # Raw counts: emission keys are (tag, word), transition keys are (previous tag, tag).
        self._emission_counts: Counter = Counter()
        self._transition_counts: Counter = Counter()
        self._tag_counts: Counter = Counter()
        self._vocabulary: Set[str] = set()
        self._sentences = 0

    def _norm(self, word: str) -> str:
        """Fold a word the way it is stored in the counts."""
        return word.lower() if self.lowercase else word

    def train(self, sentences: Iterable[TaggedSentence]) -> "HmmTagger":
        """Add the counts of tagged sentences; returns the tagger for chaining."""
        for sentence in sentences:
            pairs = [_check_pair(i, item) for i, item in enumerate(sentence)]
            previous = START
            for word, tag in pairs:
                word = self._norm(word)
                self._emission_counts[(tag, word)] += 1
                self._transition_counts[(previous, tag)] += 1
                self._tag_counts[tag] += 1
                self._vocabulary.add(word)
                previous = tag
            self._transition_counts[(previous, END)] += 1
            self._sentences += 1
        return self

    @property
    def tags(self) -> List[str]:
        """Every tag seen in training, sorted."""
        return sorted(self._tag_counts)

    @property
    def sentence_count(self) -> int:
        """Number of training sentences seen so far."""
        return self._sentences

    def _require_trained(self) -> None:
        if not self._sentences:
            raise UntrainedTaggerError("the tagger has not been trained")

    def emission_logprob(self, tag: str, word: str) -> float:
        """Add-k smoothed log P(word | tag); all unseen words share one extra vocabulary slot."""
        self._require_trained()
        if tag not in self._tag_counts:
            raise UnknownTagError(tag)
        count = self._emission_counts[(tag, self._norm(word))]
        size = len(self._vocabulary) + 1
        return math.log((count + self.k) / (self._tag_counts[tag] + self.k * size))

    def transition_logprob(self, previous: str, tag: str) -> float:
        """Add-k smoothed log P(tag | previous); previous may be START and tag may be END."""
        self._require_trained()
        for name in (previous, tag):
            if name not in self._tag_counts and name not in (START, END):
                raise UnknownTagError(name)
        outgoing = self._sentences if previous == START else self._tag_counts[previous]
        n_targets = len(self._tag_counts) + 1  # every tag plus END
        count = self._transition_counts[(previous, tag)]
        return math.log((count + self.k) / (outgoing + self.k * n_targets))

    def ambiguity_classes(self, min_count: int = 1) -> Dict[Tuple[str, ...], List[str]]:
        """
        Groups the ambiguous words of the training data by the set of tags they were observed with. A word is considered to take a tag only if it was seen with that tag at least min_count times; words left with fewer than two tags are not ambiguous and are omitted. Words appear in the form in which training stored them. Each key is the alphabetically sorted tuple of a class's tags and each value is the alphabetically sorted list of the words in that class. Classes are ordered by decreasing number of words, then by their tag tuple. A tagger without ambiguous words, including an untrained one, gives an empty dict. Raises ValueError when min_count is less than 1.

        Input-Output Arguments
        :param self: HmmTagger. The tagger whose training counts are inspected.
        :param min_count: int, optional. How many times a word must be seen with a tag for that tag to count. Defaults to 1.
        :return: Dict[Tuple[str, ...], List[str]]. Ambiguity classes mapped to their words, largest class first.
        """
        if min_count < 1:
            raise ValueError("min_count must be at least 1")
        tags_by_word: Dict[str, Set[str]] = {}
        for (tag, word), count in self._emission_counts.items():
            if count >= min_count:
                tags_by_word.setdefault(word, set()).add(tag)
        classes: Dict[Tuple[str, ...], List[str]] = {}
        for word, word_tags in tags_by_word.items():
            if len(word_tags) >= 2:
                classes.setdefault(tuple(sorted(word_tags)), []).append(word)
        ordered = sorted(classes.items(), key=lambda item: (-len(item[1]), item[0]))
        return {key: sorted(words) for key, words in ordered}

    def viterbi(self, words: Sequence[str]) -> List[str]:
        """Most likely tag sequence for the words; an empty input gives an empty list."""
        self._require_trained()
        if not words:
            return []
        tags = self.tags
        # best[i][tag] = (log score of the best path ending in tag at i, tag at i - 1)
        best: List[Dict[str, Tuple[float, str]]] = [{
            tag: (self.transition_logprob(START, tag) + self.emission_logprob(tag, words[0]), START)
            for tag in tags
        }]
        for word in words[1:]:
            column: Dict[str, Tuple[float, str]] = {}
            for tag in tags:
                score, previous = max(
                    (best[-1][prev][0] + self.transition_logprob(prev, tag), prev) for prev in tags
                )
                column[tag] = (score + self.emission_logprob(tag, word), previous)
            best.append(column)
        _, last = max((best[-1][tag][0] + self.transition_logprob(tag, END), tag) for tag in tags)
        path = [last]
        for column in reversed(best[1:]):
            path.append(column[path[-1]][1])
        path.reverse()
        return path

    def tag(self, words: Sequence[str]) -> List[Tuple[str, str]]:
        """Pair every word with its Viterbi tag."""
        return list(zip(words, self.viterbi(words)))

    def accuracy(self, sentences: Iterable[TaggedSentence]) -> float:
        """Token-level accuracy of Viterbi decoding on gold-tagged sentences; 0.0 if there are no tokens."""
        correct = total = 0
        for sentence in sentences:
            pairs = [_check_pair(i, item) for i, item in enumerate(sentence)]
            predicted = self.viterbi([word for word, _ in pairs])
            correct += sum(guess == gold for guess, (_, gold) in zip(predicted, pairs))
            total += len(pairs)
        return correct / total if total else 0.0


def train_tagger(sentences: Iterable[TaggedSentence], k: float = 0.1, lowercase: bool = True) -> HmmTagger:
    """Build and train a tagger in one call."""
    return HmmTagger(k=k, lowercase=lowercase).train(sentences)
