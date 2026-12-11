"""Phonetic keys, registered under short scheme codes, and a roll of surnames searchable by sound."""

import re
from typing import Callable, Dict, Iterable, List, Tuple

Encoder = Callable[[str], str]

_SCHEMES: Dict[str, Encoder] = {}
_NON_LETTERS = re.compile(r"[^a-z]")


class UnknownScheme(LookupError):
    """Raised when no phonetic scheme is registered under a code."""


def scheme(code: str) -> Callable[[Encoder], Encoder]:
    """Decorator that registers an encoder under an upper-case scheme code."""
    def register(func: Encoder) -> Encoder:
        _SCHEMES[code.upper()] = func
        return func
    return register


def resolve_scheme(code: str) -> Encoder:
    """Return the encoder registered under code, ignoring case and surrounding spaces; raise UnknownScheme otherwise."""
    try:
        return _SCHEMES[code.strip().upper()]
    except KeyError:
        raise UnknownScheme(f"no phonetic scheme registered as {code!r}") from None


@scheme("SKL")
def consonant_skeleton(word: str) -> str:
    """Keep the first letter plus the later consonants other than h, w and y, then collapse doubled letters."""
    letters = _NON_LETTERS.sub("", word.lower())
    if not letters:
        return ""
    skeleton = letters[0] + re.sub(r"[aeiouhwy]", "", letters[1:])
    return re.sub(r"(.)\1+", r"\1", skeleton)


@scheme("RIM")
def rhyme_key(word: str) -> str:
    """Return the last vowel group (y counts as a vowel) together with the consonants after it."""
    letters = _NON_LETTERS.sub("", word.lower())
    match = re.search(r"[aeiouy]+[^aeiouy]*$", letters)
    return match.group(0) if match else letters


class SurnameRoll:
    """An ordered roll of surnames that can be searched by how they sound."""

    def __init__(self, names: Iterable[str] = ()) -> None:
        self._names: List[str] = []
        for name in names:
            self.enrol(name)

    def enrol(self, name: str) -> None:
        """Add a surname to the end of the roll, ignoring blanks and exact repeats."""
        name = name.strip()
        if name and name not in self._names:
            self._names.append(name)

    def spot(self, text: str, code: str = "skl") -> List[Tuple[str, List[str]]]:
        """
        Finds the words of a free-text note that sound like surnames on the roll, under the phonetic scheme registered with the given code. The code is looked up the same way as everywhere else in the project, so its letter case does not matter, and a code that is not registered raises the project's scheme error. A candidate is every word that starts with an upper-case letter followed by letters or apostrophes (such as "O'Neil"); words that start in lower case are never candidates. Each candidate whose phonetic key equals the key of one or more surnames on the roll is reported together with all of those surnames in roll order, even when the candidate is itself on the roll. Candidates are reported in text order, once per occurrence; candidates without a match are skipped.

        Input-Output Arguments
        :param self: SurnameRoll. An instance of the SurnameRoll class that holds the enrolled surnames in order.
        :param text: str. The free-text note to search.
        :param code: str, optional. The code of the phonetic scheme to compare keys with. Defaults to "skl".
        :return: List[Tuple[str, List[str]]]. One (candidate word, matching surnames) pair per matching occurrence, in text order. Empty if nothing matches.
        """
        encode = resolve_scheme(code)
        by_key: Dict[str, List[str]] = {}
        for name in self._names:
            by_key.setdefault(encode(name), []).append(name)
        hits = []
        for match in re.finditer(r"\b[A-Z][A-Za-z']*", text):
            word = match.group(0)
            names = by_key.get(encode(word))
            if names:
                hits.append((word, list(names)))
        return hits

    def keyed(self, code: str = "skl") -> Dict[str, str]:
        """Map every surname on the roll to its key under the given scheme."""
        encode = resolve_scheme(code)
        return {name: encode(name) for name in self._names}
