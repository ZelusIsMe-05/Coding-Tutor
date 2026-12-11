"""Vocabulary-checked lemmatization in the spirit of WordNet's morphy.

Rules only propose lemmas; a proposal is accepted when the vocabulary knows it.
"""

from collections import Counter
from typing import Container, FrozenSet, Iterable, Iterator, List, Tuple

from inflecta.rules import SuffixRules


class UnknownLemma(LookupError):
    """Raised when none of the lemmas proposed for an inflected word is in the vocabulary."""

    def __init__(self, word: str, pos: str) -> None:
        super().__init__(f"no known lemma for {word!r} as {pos!r}")
        self.word = word
        self.pos = pos


class Vocabulary:
    """An immutable set of known lemmas, read from a word list with one lemma per line."""

    def __init__(self, lemmas: Iterable[str]) -> None:
        cleaned = (self.clean(line) for line in lemmas)
        self._lemmas: FrozenSet[str] = frozenset(word for word in cleaned if word)

    @staticmethod
    def clean(line: str) -> str:
        """Drop a trailing '# comment', strip the line and lower-case it."""
        return line.split("#", 1)[0].strip().lower()

    @classmethod
    def from_text(cls, text: str) -> "Vocabulary":
        """Build a vocabulary from the contents of a word-list file."""
        return cls(text.splitlines())

    @classmethod
    def merged(cls, *vocabularies: "Vocabulary") -> "Vocabulary":
        """A vocabulary that knows every lemma of the given ones."""
        return cls(word for vocabulary in vocabularies for word in vocabulary)

    def __contains__(self, word: object) -> bool:
        return word in self._lemmas

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._lemmas))

    def __len__(self) -> int:
        return len(self._lemmas)


def lemmatize(word: str, pos: str, vocabulary: Container[str]) -> str:
    """
    Returns the dictionary form (lemma) of a possibly inflected word. The word is stripped and lower-cased first, and an empty word raises ValueError. A word that is itself in the vocabulary is returned as it is, whatever the part of speech. Otherwise the project's suffix-detachment rules for the part of speech, which also understand the usual short names of the parts of speech, propose candidate lemmas in their priority order, and the first candidate found in the vocabulary is returned. When no proposed candidate is in the vocabulary, the project's unknown-lemma error is raised; a part of speech without rules is reported by the rules themselves as a KeyError.

    Input-Output Arguments
    :param word: str. The word form to lemmatize, possibly capitalized or surrounded by spaces.
    :param pos: str. The part of speech of the word, written out or as a short name, in any case.
    :param vocabulary: Container[str]. The known lemmas, in lower case.
    :return: str. The lemma of the word.
    """
    form = word.strip().lower()
    if not form:
        raise ValueError("cannot lemmatize an empty word")
    if form in vocabulary:
        return form
    for candidate in SuffixRules.candidates(form, pos):
        if candidate in vocabulary:
            return candidate
    raise UnknownLemma(form, pos)


def lemmatize_tagged(pairs: Iterable[Tuple[str, str]], vocabulary: Container[str]) -> List[str]:
    """Lemmatize (word, pos) pairs, keeping the lower-cased word when no lemma is known."""
    lemmas: List[str] = []
    for word, pos in pairs:
        try:
            lemmas.append(lemmatize(word, pos, vocabulary))
        except UnknownLemma as error:
            lemmas.append(error.word)
    return lemmas


def lemma_frequencies(pairs: Iterable[Tuple[str, str]], vocabulary: Container[str]) -> Counter:
    """Count lemmas over tagged tokens, skipping blank words."""
    usable = [(word, pos) for word, pos in pairs if word.strip()]
    return Counter(lemmatize_tagged(usable, vocabulary))


def unknown_forms(pairs: Iterable[Tuple[str, str]], vocabulary: Container[str]) -> List[str]:
    """The distinct lower-cased words that have no known lemma, in first-seen order."""
    missing: List[str] = []
    for word, pos in pairs:
        try:
            lemmatize(word, pos, vocabulary)
        except UnknownLemma as error:
            if error.word not in missing:
                missing.append(error.word)
    return missing
