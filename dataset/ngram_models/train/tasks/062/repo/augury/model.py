"""Word n-gram language model that counts every order up to n and scores text."""

import math
import re
from collections import Counter
from typing import Collection, Dict, Iterable, Iterator, List, Sequence, Set, Tuple

from augury.estimators import lookup_estimator

BOS = "<s>"
EOS = "</s>"
UNK = "<unk>"
NUM = "<num>"

# Words (with inner apostrophes) and numbers; punctuation is not modelled.
TOKEN_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)*|\d+(?:[.,]\d+)*")
NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)*")

Context = Tuple[str, ...]


def raw_tokens(sentence: str) -> List[str]:
    """Pull the words and numbers out of a sentence; punctuation is dropped."""
    return TOKEN_RE.findall(sentence)


def fold_token(token: str) -> str:
    """Lower-case a token and collapse every number to the shared number token."""
    lowered = token.lower()
    return NUM if NUMBER_RE.fullmatch(lowered) else lowered


def normalize_token(token: str, vocab: Collection[str]) -> str:
    """Fold a token the way training text is folded and map it into vocab.

    Sentence markers are kept as they are; any other folded token that is not in
    vocab becomes the unknown-word token.
    """
    if token in (BOS, EOS):
        return token
    folded = fold_token(token)
    return folded if folded in vocab else UNK


class NgramModel:
    """Counts which word followed which context, for every context length below ``order``."""

    def __init__(self, order: int = 2, min_count: int = 1) -> None:
        if order < 1:
            raise ValueError("order must be at least 1")
        if min_count < 1:
            raise ValueError("min_count must be at least 1")
        self.order = order
        self.min_count = min_count
        self._vocab: Set[str] = set()
        # context tuple -> Counter of the words seen right after it; the empty
        # tuple holds the unigram counts of every predicted token
        self._followers: Dict[Context, Counter] = {}
        self._sentences = 0

    # ------------------------------------------------------------------ training

    def fit(self, sentences: Iterable[str]) -> "NgramModel":
        """Train on raw sentences, replacing any earlier counts.

        Words seen fewer than min_count times become the unknown-word token. The
        vocabulary holds the kept words plus the unknown-word and end-of-sentence
        tokens; the start marker is never predicted, so it is not part of it.
        """
        folded = [[fold_token(t) for t in raw_tokens(s)] for s in sentences]
        frequency = Counter(t for sent in folded for t in sent)
        self._vocab = {w for w, c in frequency.items() if c >= self.min_count} | {UNK, EOS}
        self._followers = {}
        self._sentences = 0
        for sent in folded:
            self._count_sentence([w if w in self._vocab else UNK for w in sent])
        return self

    def _count_sentence(self, words: Sequence[str]) -> None:
        """Record, for every context length below the order, which word followed which context."""
        padded = [BOS] * (self.order - 1) + list(words) + [EOS]
        for i in range(self.order - 1, len(padded)):
            for size in range(self.order):
                context = tuple(padded[i - size:i])
                self._followers.setdefault(context, Counter())[padded[i]] += 1
        self._sentences += 1

    # ------------------------------------------------------------------ inspection

    @property
    def sentence_count(self) -> int:
        """Number of sentences the model was trained on."""
        return self._sentences

    def known(self, word: str) -> bool:
        """True if the word, folded like training text, is in the vocabulary."""
        return fold_token(word) in self._vocab

    def followers(self, *context: str) -> Counter:
        """Return a copy of the counts of words seen right after an already folded context."""
        return Counter(self._followers.get(tuple(context), ()))

    # ------------------------------------------------------------------ scoring

    def probe(self, expression: str, estimator: str = "mle") -> float:
        """
        Evaluates a textbook-style probability expression such as "P(sat | the cat)" against the model. The expression is one or more factors written "P(word | context words)" or "P(word)", joined by "*"; the "P" may be lower case and spaces around the parts are free. The result is the product of the factor probabilities. Every word is normalized exactly as the training text was, so capitalization, numbers and words outside the vocabulary are treated the way the model saw them, and sentence markers can be used in contexts. Each factor is computed by the named estimator, which is looked up by name or alias in the package's estimator registry, from how often the word followed that context in training, how often anything followed that context, and the size of the model's vocabulary. A context the model never saw simply has no counts. Raises ValueError when any factor is malformed; an unknown estimator name raises the registry's own error.

        Input-Output Arguments
        :param self: NgramModel. A trained model that holds the context counts and the vocabulary.
        :param expression: str. The probability expression to evaluate, for example "P(the | <s>) * P(cat | the)".
        :param estimator: str, optional. Name or alias of the estimator to use. Defaults to "mle".
        :return: float. The product of the probabilities of all factors.
        """
        estimate = lookup_estimator(estimator)
        vocab_size = len(self._vocab)
        result = 1.0
        for piece in expression.split("*"):
            match = re.fullmatch(r"\s*[Pp]\(\s*([^\s|()]+)\s*(?:\|([^|()]*))?\)\s*", piece)
            if match is None:
                raise ValueError(f"malformed probability factor: {piece.strip()!r}")
            word = normalize_token(match.group(1), self._vocab)
            context = tuple(normalize_token(t, self._vocab) for t in (match.group(2) or "").split())
            followers = self._followers.get(context, Counter())
            result *= estimate(followers[word], sum(followers.values()), vocab_size)
        return result

    def sentence_logprob(self, sentence: str, estimator: str = "laplace") -> float:
        """Natural-log probability of a raw sentence under the full model order, end marker included."""
        estimate = lookup_estimator(estimator)
        words = [normalize_token(t, self._vocab) for t in raw_tokens(sentence)]
        padded = [BOS] * (self.order - 1) + words + [EOS]
        total = 0.0
        for i in range(self.order - 1, len(padded)):
            followers = self._followers.get(tuple(padded[i - self.order + 1:i]), Counter())
            p = estimate(followers[padded[i]], sum(followers.values()), len(self._vocab))
            if p == 0.0:
                return float("-inf")
            total += math.log(p)
        return total

    def perplexity(self, sentences: Iterable[str], estimator: str = "laplace") -> float:
        """Per-token perplexity over the sentences; each end marker counts as a token."""
        log_total, tokens = 0.0, 0
        for sentence in sentences:
            log_total += self.sentence_logprob(sentence, estimator)
            tokens += len(raw_tokens(sentence)) + 1
        if tokens == 0:
            raise ValueError("no tokens to evaluate")
        return math.exp(-log_total / tokens)

    def most_likely_next(self, context: Sequence[str], k: int = 3) -> List[Tuple[str, int]]:
        """The k most frequent followers of a raw context, ties broken alphabetically."""
        size = min(len(context), self.order - 1)
        key = tuple(normalize_token(t, self._vocab) for t in context[len(context) - size:])
        counts = self._followers.get(key, Counter())
        return sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:k]

    def rows(self) -> Iterator[Tuple[str, str, int]]:
        """Yield (context, word, count) rows, context joined by spaces, in sorted order."""
        for context in sorted(self._followers):
            for word, count in sorted(self._followers[context].items()):
                yield " ".join(context), word, count


def train(sentences: Iterable[str], order: int = 2, min_count: int = 1) -> NgramModel:
    """Convenience wrapper: build a model of the given order and fit it."""
    return NgramModel(order=order, min_count=min_count).fit(sentences)
