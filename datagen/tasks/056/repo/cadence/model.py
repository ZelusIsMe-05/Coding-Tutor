"""Bigram language model smoothed with interpolated absolute discounting."""

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

BOS = "<s>"
EOS = "</s>"


class BigramModel:
    """Word bigram model. Observed bigram counts give up a fixed discount, and the freed
    probability mass is shared out according to add-one unigram frequencies."""

    def __init__(self, discount: float = 0.75) -> None:
        self._unigrams: Counter = Counter()
        self._followers: Dict[str, Counter] = defaultdict(Counter)
        self._tokens = 0
        self.discount = discount

    @property
    def discount(self) -> float:
        """Amount subtracted from every observed bigram count; strictly between 0 and 1."""
        return self._discount

    @discount.setter
    def discount(self, value: float) -> None:
        if not 0.0 < value < 1.0:
            raise ValueError(f"discount must be strictly between 0 and 1, got {value}")
        self._discount = float(value)

    @property
    def vocabulary(self) -> List[str]:
        """Every word seen in training, end marker included, in alphabetical order."""
        return sorted(self._unigrams)

    def fit(self, sentences: Iterable[Sequence[str]]) -> "BigramModel":
        """Count the bigrams of every sentence padded with BOS and EOS; returns self."""
        for sentence in sentences:
            padded = [BOS, *sentence, EOS]
            for prev, word in zip(padded, padded[1:]):
                self._followers[prev][word] += 1
                self._unigrams[word] += 1
                self._tokens += 1
        return self

    def count(self, prev: str, word: str) -> int:
        """How many times word directly followed prev in training."""
        followers = self._followers.get(prev)
        return followers[word] if followers else 0

    def _unigram(self, word: str) -> float:
        """Add-one unigram estimate with one extra slot reserved for unknown words."""
        return (self._unigrams[word] + 1) / (self._tokens + len(self._unigrams) + 1)

    def estimate(self, word: str, prev: str) -> float:
        """P(word | prev): the discounted bigram relative frequency plus the freed mass
        (discount * distinct followers of prev / occurrences of prev) times the unigram
        estimate. A history never seen in training uses the unigram estimate alone."""
        followers = self._followers.get(prev)
        if not followers:
            return self._unigram(word)
        history = sum(followers.values())
        kept = max(followers[word] - self._discount, 0.0) / history
        freed = self._discount * len(followers) / history
        return kept + freed * self._unigram(word)

    def weigh_options(self, prev: str, options: Iterable[str],
                      following: Optional[str] = None) -> List[Tuple[str, float]]:
        """
        Scores candidate words for a gap that comes right after prev, for example to choose between easily confused spellings. Each distinct candidate gets the natural logarithm of the model's smoothed probability of the candidate given prev; when a following word is given, the log probability of that word given the candidate is added as well. Duplicate candidates are scored once, at their first position. The result is ordered from the highest score to the lowest, and candidates with equal scores keep their order from options. An empty set of options raises ValueError.

        Input-Output Arguments
        :param self: BigramModel. A fitted model providing the smoothed bigram probabilities and the current discount.
        :param prev: str. The word just before the gap.
        :param options: Iterable[str]. Candidate words for the gap.
        :param following: str, optional. The word right after the gap, if known. Defaults to None.
        :return: List[Tuple[str, float]]. (candidate, log score) pairs, best first.
        """
        candidates = list(dict.fromkeys(options))
        if not candidates:
            raise ValueError("options must contain at least one word")
        scored = []
        for word in candidates:
            score = math.log(self.estimate(word, prev))
            if following is not None:
                score += math.log(self.estimate(following, word))
            scored.append((word, score))
        scored.sort(key=lambda pair: -pair[1])
        return scored

    def greedy_continue(self, prev: str, max_words: int = 10) -> List[str]:
        """Keep appending the most frequent follower of the last word (ties alphabetical)
        until the end marker, an unseen history or max_words words."""
        words: List[str] = []
        while len(words) < max_words:
            followers = self._followers.get(prev)
            if not followers:
                break
            prev = min(followers, key=lambda word: (-followers[word], word))
            if prev == EOS:
                break
            words.append(prev)
        return words

    def __contains__(self, word: object) -> bool:
        return word in self._unigrams

    def __len__(self) -> int:
        return len(self._unigrams)
