"""Interpolated next-word prediction on top of an NGramCounter."""

import math
from dataclasses import dataclass
from typing import Dict, List, Sequence

from chainlet.counts import NGramCounter
from chainlet.settings import EOS, MIX_WEIGHTS


@dataclass(frozen=True, eq=False)
class Continuation:
    """A candidate next word with its score.

    Adding two continuations of the same word sums their scores. Equality tolerates
    float rounding, and sorting puts the higher score first, breaking ties alphabetically.
    """

    word: str
    score: float

    def __add__(self, other: "Continuation") -> "Continuation":
        if not isinstance(other, Continuation):
            return NotImplemented
        if other.word != self.word:
            raise ValueError(f"cannot add continuations of {self.word!r} and {other.word!r}")
        return Continuation(self.word, self.score + other.score)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Continuation):
            return NotImplemented
        return self.word == other.word and math.isclose(self.score, other.score, abs_tol=1e-12)

    def __hash__(self) -> int:
        return hash(self.word)

    def __lt__(self, other: "Continuation") -> bool:
        if not isinstance(other, Continuation):
            return NotImplemented
        if math.isclose(self.score, other.score, abs_tol=1e-12):
            return self.word < other.word
        return self.score > other.score


def total_score(continuations: Sequence[Continuation]) -> float:
    """Sum of the scores of the given continuations."""
    return math.fsum(c.score for c in continuations)


def blend_next(counter: NGramCounter, history: Sequence[str], top_k: int = 3) -> List[Continuation]:
    """
    Predicts the most likely next words after a history by linearly interpolating the maximum-likelihood estimates of every n-gram order the project mixes. For each mixed order, the estimate of a word is how often it followed the history's context of that order divided by how often that context was followed by anything; a history that is too short for an order is padded with sentence-start markers the same way sentences are padded when they are counted. Each estimate is multiplied by the project's fixed interpolation weight for its order, and the weighted estimates of the same word are added together. An order whose context was never seen contributes nothing, and the remaining weights are not renormalized. The end-of-sentence marker is ranked like any other word. The result is ordered by score, highest first, with equal scores in alphabetical order. Raises ValueError if top_k is smaller than 1.

    Input-Output Arguments
    :param counter: NGramCounter. The n-gram counts collected from the training sentences.
    :param history: Sequence[str]. The words seen so far, oldest first. May be empty.
    :param top_k: int, optional. The maximum number of continuations to return. Defaults to 3.
    :return: List[Continuation]. At most top_k continuations, each holding a word and its interpolated score, best first.
    """
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    merged: Dict[str, Continuation] = {}
    for order, weight in MIX_WEIGHTS.items():
        seen = counter.followers(history, order)
        total = sum(seen.values())
        if total == 0:
            continue
        for word, count in seen.items():
            piece = Continuation(word, weight * count / total)
            merged[word] = merged[word] + piece if word in merged else piece
    return sorted(merged.values())[:top_k]


def complete(counter: NGramCounter, prefix: Sequence[str], max_words: int = 20) -> List[str]:
    """Greedily extend a prefix with the best continuation until the end marker or max_words."""
    words = list(prefix)
    for _ in range(max_words):
        best = blend_next(counter, words, top_k=1)
        if not best or best[0].word == EOS:
            break
        words.append(best[0].word)
    return words[len(prefix):]


def as_distribution(continuations: Sequence[Continuation]) -> Dict[str, float]:
    """Rescale continuation scores so they sum to one; empty if there is nothing to scale."""
    total = total_score(continuations)
    if total <= 0:
        return {}
    return {c.word: c.score / total for c in continuations}
