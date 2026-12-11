"""Count-based n-gram language model with greedy autocompletion."""

from collections import Counter, defaultdict
from itertools import chain, islice, repeat
from typing import Dict, Iterable, List, Sequence, Tuple

from sequitur.settings import DEFAULT_ORDER, MIN_PREDICTION_SHARE, MIN_WORD_COUNT

Context = Tuple[str, ...]


class NGramModel:
    """An order-n word model; rare training words are mapped to an unknown-word symbol."""

    START = "<s>"
    END = "</s>"
    UNK = "<unk>"

    def __init__(self, order: int = DEFAULT_ORDER, min_word_count: int = MIN_WORD_COUNT) -> None:
        if order < 2:
            raise ValueError("order must be at least 2")
        self.order = order
        self.min_word_count = min_word_count
        self._vocab: set = set()
        self._followers: Dict[Context, Counter] = defaultdict(Counter)

    def fit(self, sentences: Iterable[Sequence[str]]) -> "NGramModel":
        """Count the n-grams of tokenized sentences padded with START and END.

        Words seen fewer than min_word_count times become UNK. UNK is never stored
        as a continuation, because the model must not suggest it.
        """
        sentences = [list(s) for s in sentences]
        freq = Counter(chain.from_iterable(sentences))
        self._vocab = {word for word, count in freq.items() if count >= self.min_word_count}
        self._followers = defaultdict(Counter)
        for sentence in sentences:
            padded = list(chain(repeat(self.START, self.order - 1), map(self._known, sentence), [self.END]))
            for gram in zip(*(islice(padded, i, None) for i in range(self.order))):
                if gram[-1] != self.UNK:
                    self._followers[gram[:-1]][gram[-1]] += 1
        return self

    def _known(self, word: str) -> str:
        """The word itself if it is in the vocabulary, otherwise UNK."""
        return word if word in self._vocab else self.UNK

    def autocomplete(self, history: Sequence[str], max_words: int = 5) -> List[str]:
        """
        Greedily extends a sentence that begins with the given words. At each step the model looks at the context formed by the last few words (the beginning of the sentence counts as context, and words the model never learned are treated like any other unknown word) and picks the continuation seen most often after that context, breaking ties alphabetically. Completion stops when max_words words have been added, when the context was never seen, when the best continuation is the end of the sentence (which is not returned), or when the best continuation is too uncertain, that is, when its share of all continuations observed after the context is below the project's minimum prediction share. Raises ValueError if max_words is negative.

        Input-Output Arguments
        :param self: NGramModel. A trained model.
        :param history: Sequence[str]. The words typed so far; may be empty.
        :param max_words: int, optional. The maximum number of words to add. Defaults to 5.
        :return: List[str]. The suggested next words, in order. Empty when nothing can be suggested.
        """
        if max_words < 0:
            raise ValueError("max_words must be non-negative")
        words = list(chain(repeat(self.START, self.order - 1), map(self._known, history)))
        completion: List[str] = []
        while len(completion) < max_words:
            followers = self._followers.get(tuple(words[len(words) - self.order + 1:]))
            if not followers:
                break
            best, count = min(followers.items(), key=lambda item: (-item[1], item[0]))
            if best == self.END or count / sum(followers.values()) < MIN_PREDICTION_SHARE:
                break
            completion.append(best)
            words.append(best)
        return completion

    def vocabulary(self) -> List[str]:
        """Known words in alphabetical order, without the special symbols."""
        return sorted(self._vocab)
