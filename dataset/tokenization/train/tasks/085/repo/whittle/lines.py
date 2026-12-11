"""Line-level tokenization: words, URLs, symbols and English contractions."""

import re
from collections import Counter
from typing import Dict, Iterable, List, Tuple

from whittle.lexicon import ABBREVIATIONS, CONTRACTIONS
from whittle.normalize import fold_apostrophes

# Alternatives are tried in order, so a URL wins over the word it starts with.
_TOKEN_RE = re.compile(
    r"""
    (?P<url>(?:https?://|www\.)[^\s<>"]*[^\s<>".,;:!?)\]'])   # URL without trailing punctuation
    | (?P<word>[^\W_]+(?:['-][^\W_]+)*)                         # word, inner ' or - allowed
    | (?P<other>\S)                                             # any other single character
    """,
    re.VERBOSE,
)

_SENTENCE_FINAL = frozenset({".", "!", "?"})
_NO_SPACE_BEFORE = frozenset({".", ",", ";", ":", "!", "?", ")", "]"})


def split_lines(text: str) -> List[str]:
    """Split text into lines, stripping each one and dropping blank lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def is_url(token: str) -> bool:
    """True if the whole token is a URL as the line tokenizer recognizes it."""
    match = _TOKEN_RE.fullmatch(token)
    return match is not None and match.lastgroup == "url"


def analyze_line(text: str, keep: Iterable[str] = ()) -> List[Tuple[str, str]]:
    """
    Splits one line of raw text into tokens and pairs every token with its normalized form. Typographic apostrophes are first turned into plain ones (this never changes the length of the line), so returned surfaces always use the plain apostrophe. URLs are kept whole as single tokens, without trailing punctuation, and are normalized to themselves. Ordinary words (runs of letters and digits, possibly joined by inner apostrophes or hyphens) are normalized to lower case, and every other non-space character is a token of its own, normalized to itself. A word that is a known English contraction is matched case-insensitively and split into a host token and a clitic token exactly as the project's contraction table prescribes, keeping the original casing of the surface; each part is paired with the full word it stands for. Contractions listed in keep are never split, whatever their case or apostrophe style. A blank line gives an empty list.

    Input-Output Arguments
    :param text: str. One line of raw text.
    :param keep: Iterable[str], optional. Contractions that must stay whole tokens. Defaults to an empty tuple.
    :return: List[Tuple[str, str]]. (surface, normalized form) pairs in the order the tokens appear.
    """
    text = fold_apostrophes(text)
    protected = {fold_apostrophes(word).lower() for word in keep}
    pairs: List[Tuple[str, str]] = []
    for match in _TOKEN_RE.finditer(text):
        surface = match.group()
        if match.lastgroup != "word":
            pairs.append((surface, surface))
            continue
        lowered = surface.lower()
        entry = None if lowered in protected else CONTRACTIONS.get(lowered)
        if entry is None:
            pairs.append((surface, lowered))
            continue
        split_at, host_norm, clitic_norm = entry
        pairs.append((surface[:split_at], host_norm))
        pairs.append((surface[split_at:], clitic_norm))
    return pairs


def analyze_text(text: str, keep: Iterable[str] = ()) -> List[List[Tuple[str, str]]]:
    """Analyze every non-blank line of a text separately."""
    keep = list(keep)
    return [analyze_line(line, keep) for line in split_lines(text)]


def norm_frequencies(text: str, keep: Iterable[str] = ()) -> Dict[str, int]:
    """Count the normalized forms of all word tokens in a text, most frequent first."""
    counts = Counter(norm for line in analyze_text(text, keep) for surface, norm in line
                     if any(ch.isalnum() for ch in surface))
    return {norm: n for norm, n in sorted(counts.items(), key=lambda item: (-item[1], item[0]))}


def sentence_breaks(pairs: List[Tuple[str, str]]) -> List[int]:
    """Indices of tokens that end a sentence; a period after a known abbreviation does not."""
    breaks = []
    for i, (surface, _) in enumerate(pairs):
        if surface not in _SENTENCE_FINAL:
            continue
        if surface == "." and i > 0 and pairs[i - 1][1] + "." in ABBREVIATIONS:
            continue
        breaks.append(i)
    return breaks


def detokenize(pairs: List[Tuple[str, str]]) -> str:
    """Join token surfaces back into a readable line, gluing clitics and closing punctuation."""
    out = ""
    for surface, _ in pairs:
        glue = surface in _NO_SPACE_BEFORE or surface.startswith("'") or surface.lower() == "n't"
        out += surface if (glue or not out) else " " + surface
    return out
