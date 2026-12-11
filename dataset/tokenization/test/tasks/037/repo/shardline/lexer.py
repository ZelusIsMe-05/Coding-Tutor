"""Regex tokenizer for raw social-media text that keeps character offsets."""

import re
from dataclasses import dataclass
from typing import List

# Order matters: links and tags must win over plain words and punctuation.
_TOKEN_RE = re.compile(
    r"(?P<url>(?:https?://|www\.)[^\s<>\"']*[^\s<>\"'.,;:!?)\]])"
    r"|(?P<tag>[@#]\w+)"
    r"|(?P<word>\w+(?:'\w+)*)"
    r"|(?P<punct>[^\w\s]+)"
)


@dataclass(frozen=True)
class Token:
    """A token with its kind ('url', 'tag', 'word' or 'punct') and its [start, end) offsets."""

    text: str
    kind: str
    start: int
    end: int


def scan_tokens(text: str) -> List[Token]:
    """Tokenize raw text. Links and @/# tags stay whole and a link never ends in punctuation;
    contractions such as "don't" stay one word; each run of punctuation marks is one token."""
    return [
        Token(match.group(), match.lastgroup or "punct", match.start(), match.end())
        for match in _TOKEN_RE.finditer(text)
    ]


def word_tokens(text: str) -> List[str]:
    """Return the lower-cased word tokens of the text, skipping links, tags and punctuation."""
    return [token.text.lower() for token in scan_tokens(text) if token.kind == "word"]


def split_contraction(word: str) -> List[str]:
    """Split a contraction into host and clitic: "don't" -> ["do", "n't"], "we'll" -> ["we", "'ll"]."""
    if word.lower().endswith("n't") and len(word) > 3:
        return [word[:-3], word[-3:]]
    head, sep, tail = word.partition("'")
    if not sep or not head or not tail:
        return [word]
    return [head, sep + tail]
