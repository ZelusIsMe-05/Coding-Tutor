"""Word tokenizer that keeps URLs whole and splits contractions.

Tokens come out as (surface, norm) pairs: the surface is the text exactly as
written, the norm is the form used for counting and lookup.
"""

import re
from collections import Counter
from typing import Iterable, List, Optional, Tuple

from cleaver.errors import TokenLimitError
from cleaver.special import SPECIAL_CASES

Pair = Tuple[str, str]

_OPENERS = "([{\"'"
_CLOSERS = ")]}\"'.,;:!?"
_URL_RE = re.compile(r"^(?:[a-z][a-z0-9+.-]*://|www\.)\S+$", re.IGNORECASE)

# When surfaces are glued back together, these never take a space before them
# and the openers never take a space after them.
_ATTACH_LEFT = frozenset(")]},;:!?.") | {"...", "n't", "'m", "'re", "'s"}
_ATTACH_RIGHT = frozenset("([{")


def peel_punctuation(chunk: str) -> Tuple[List[str], str, List[str]]:
    """Split a whitespace-free chunk into (leading, core, trailing) punctuation.

    Opening and closing marks are peeled one character at a time, except that a
    trailing run of periods (an ellipsis) stays together as a single piece.
    """
    start = 0
    leading: List[str] = []
    while start < len(chunk) and chunk[start] in _OPENERS:
        leading.append(chunk[start])
        start += 1
    end = len(chunk)
    trailing: List[str] = []
    while end > start and chunk[end - 1] in _CLOSERS:
        if chunk[end - 1] == ".":
            dots = end - 1
            while dots > start and chunk[dots - 1] == ".":
                dots -= 1
            trailing.append(chunk[dots:end])
            end = dots
        else:
            trailing.append(chunk[end - 1])
            end -= 1
    trailing.reverse()
    return leading, chunk[start:end], trailing


def has_url(text: str) -> bool:
    """Return True when any whitespace-separated chunk of the text is a URL."""
    return any(_URL_RE.match(peel_punctuation(chunk)[1]) for chunk in text.split())


def cleave(text: str, max_tokens: Optional[int] = None) -> List[Pair]:
    """
    Splits raw text into (surface, norm) token pairs. The text is cut on whitespace, and each chunk loses its opening and closing punctuation, which become tokens of their own. What remains is kept whole if it is a URL (its norm is the URL exactly as written); it is split into the fixed pieces registered for it if it is one of the project's special-case words such as contractions (matched regardless of case; each piece keeps the original casing of its letters and takes its registered normal form, or its own lower-cased spelling when none is registered); otherwise it becomes one token whose norm is its lower-cased form. Punctuation tokens are their own norm. When a token budget is given and the text needs more tokens than that, the project's token-limit error is raised, reporting the budget and the character offset of the chunk that went over it.

    Input-Output Arguments
    :param text: str. The raw text to tokenize.
    :param max_tokens: Optional[int], optional. The largest number of tokens the caller accepts, or None for no limit. Defaults to None.
    :return: List[Tuple[str, str]]. The (surface, norm) pairs in text order. Empty for blank text.
    """
    pairs: List[Tuple[str, str]] = []
    for match in re.finditer(r"\S+", text):
        leading, core, trailing = peel_punctuation(match.group())
        pieces = [(mark, mark) for mark in leading]
        if _URL_RE.match(core):
            pieces.append((core, core))
        elif core.lower() in SPECIAL_CASES:
            position = 0
            for entry in SPECIAL_CASES[core.lower()]:
                width = len(entry["orth"])
                pieces.append((core[position:position + width], entry.get("norm", entry["orth"])))
                position += width
        elif core:
            pieces.append((core, core.lower()))
        pieces.extend((mark, mark) for mark in trailing)
        if max_tokens is not None and len(pairs) + len(pieces) > max_tokens:
            raise TokenLimitError(max_tokens, match.start())
        pairs.extend(pieces)
    return pairs


def surfaces(text: str) -> List[str]:
    """Return only the surface strings of the text's tokens."""
    return [surface for surface, _ in cleave(text)]


def norm_counts(texts: Iterable[str]) -> Counter:
    """Count normalized tokens over several texts."""
    counts: Counter = Counter()
    for text in texts:
        counts.update(norm for _, norm in cleave(text))
    return counts


def rejoin(tokens: Iterable[str]) -> str:
    """Glue surface tokens back into text, without spaces before closers and clitics."""
    parts: List[str] = []
    for token in tokens:
        if parts and token.lower() not in _ATTACH_LEFT and parts[-1] not in _ATTACH_RIGHT:
            parts.append(" ")
        parts.append(token)
    return "".join(parts)
