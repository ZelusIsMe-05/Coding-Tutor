"""Word-level tokenizer for English web text."""

import re
from typing import List, Optional

from chisel.errors import TokenLimitExceeded
from chisel.normalize import clean

# Web addresses stay whole; punctuation glued to their end is not part of them.
URL_RE = re.compile(r"""(?:https?://|www\.)[^\s<>"]*[^\s<>".,;:!?)\]}']""")

_PIECE = re.compile(r"\w+(?:'\w+)*|\S")
_CLITICS = ("n't", "'ll", "'re", "'ve", "'m", "'s", "'d")


def split_chunk(chunk: str) -> List[str]:
    """Split a whitespace-free chunk into words and single punctuation marks, detaching
    English clitics Penn-Treebank style: "can't" -> "ca" "n't", "we're" -> "we" "'re"."""
    tokens = []
    for piece in _PIECE.findall(chunk):
        lowered = piece.lower()
        for clitic in _CLITICS:
            if lowered.endswith(clitic) and len(piece) > len(clitic):
                tokens.append(piece[:-len(clitic)])
                tokens.append(piece[-len(clitic):])
                break
        else:
            tokens.append(piece)
    return tokens


def word_tokens(text: str, limit: Optional[int] = None) -> List[str]:
    """
    Splits raw text into word, punctuation and web-address tokens. The text is first put through the project's standard text cleanup and then cut at whitespace. A web address (one with an http or https scheme, or one starting with www.) is kept as a single token exactly as written, and any punctuation right before or after it becomes separate tokens. Everything else is split into words and single punctuation marks, with English contractions separated into a stem and a clitic in the project's usual style. Blank text gives an empty list. When a limit is given and the text yields more tokens than that, the project's token-limit error is raised; a limit below 1 raises ValueError.

    Input-Output Arguments
    :param text: str. Raw text, possibly with typographic quotes and invisible characters.
    :param limit: int, optional. Maximum number of tokens the caller accepts. Defaults to None, meaning no limit.
    :return: List[str]. The tokens in text order.
    """
    if limit is not None and limit < 1:
        raise ValueError("limit must be at least 1")
    tokens: List[str] = []
    for chunk in clean(text).split():
        match = URL_RE.search(chunk)
        if match is None:
            tokens.extend(split_chunk(chunk))
            continue
        tokens.extend(split_chunk(chunk[:match.start()]))
        tokens.append(match.group())
        tokens.extend(split_chunk(chunk[match.end():]))
    if limit is not None and len(tokens) > limit:
        raise TokenLimitExceeded(limit, len(tokens))
    return tokens


def count_words(text: str) -> int:
    """Number of tokens in text that contain at least one letter or digit."""
    return sum(1 for token in word_tokens(text) if any(ch.isalnum() for ch in token))


def is_url(token: str) -> bool:
    """True when the whole token is a web address in the tokenizer's sense."""
    return URL_RE.fullmatch(token) is not None
