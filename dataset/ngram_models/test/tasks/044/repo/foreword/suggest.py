"""Next-word suggestions for a typing assistant, backed by trigram counts."""

from typing import Iterable, List, Sequence, Tuple

from foreword.counts import BOS, EOS, NgramCounts

CONTEXT_WORDS = 2


def context_key(history: Sequence[str]) -> Tuple[str, ...]:
    """Return the counts key for a sentence typed so far.

    The key holds the last CONTEXT_WORDS words, lower-cased and left-padded with BOS when fewer were typed.
    """
    recent = [word.lower() for word in list(history)[-CONTEXT_WORDS:]]
    return tuple([BOS] * (CONTEXT_WORDS - len(recent)) + recent)


class Autocomplete:
    """Suggests the next word from what the user has typed so far in the current sentence."""

    def __init__(self) -> None:
        self._counts = NgramCounts(order=CONTEXT_WORDS + 1)

    def train(self, sentences: Iterable[Sequence[str]]) -> None:
        """Count every sentence (a list of words) after lower-casing it."""
        for sentence in sentences:
            self._counts.add_sentence([word.lower() for word in sentence])

    def shortlist(self, history: Sequence[str], k: int = 3) -> List[Tuple[str, float]]:
        """
        Suggests the most likely next words after what has been typed so far in the current sentence. The history is turned into a context exactly the way the model keys its counts (only the most recent words matter, and a short history is taken to be at the start of a sentence). If that context was never seen in training, its oldest word is dropped again and again until a context with known continuations is found, down to the empty context. The probability of a suggestion is its count after the chosen context divided by the total count of all continuations of that context. Suggestions are ordered by count, highest first; ties go to the word that followed the context earliest in training. The end-of-sentence marker can be suggested like any other word. An untrained model returns an empty list, and a `k` below one raises ValueError.

        Input-Output Arguments
        :param self: Autocomplete. The assistant, which holds the n-gram counts it was trained on.
        :param history: Sequence[str]. The words typed so far in the sentence, oldest first; may be empty.
        :param k: int, optional. The maximum number of suggestions. Defaults to 3.
        :return: List[Tuple[str, float]]. Up to k (word, probability) pairs, best first.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        key = context_key(history)
        row = self._counts.continuations(key)
        while not row and key:
            key = key[1:]
            row = self._counts.continuations(key)
        if not row:
            return []
        total = sum(count for _first, count in row.values())
        ranked = sorted(row.items(), key=lambda item: (-item[1][1], item[1][0]))
        return [(word, count / total) for word, (_first, count) in ranked[:k]]

    def known_words(self) -> List[str]:
        """Return the trained vocabulary in alphabetical order, without the sentence markers."""
        return sorted(word for word in self._counts.vocabulary() if word not in (BOS, EOS))
