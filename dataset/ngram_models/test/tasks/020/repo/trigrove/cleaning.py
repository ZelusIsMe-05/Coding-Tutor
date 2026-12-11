"""Turning raw text into the token stream the n-gram models are trained on."""

import re
from typing import Iterable, List

NUM_TOKEN = "<num>"

# a word is a run of letters or digits, optionally glued by inner apostrophes, dots or commas
_WORD = re.compile(r"[a-z0-9]+(?:['.,][a-z0-9]+)*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def clean_tokens(text: str) -> List[str]:
    """Split raw text into model tokens.

    Text is lower-cased, numbers such as 1999, 1,200 or 3.5 become ``<num>``, a possessive
    's is split off as its own token ("cat's" -> "cat", "'s"), and other punctuation is dropped.
    """
    tokens: List[str] = []
    for raw in _WORD.findall(text.lower()):
        if _NUMBER.fullmatch(raw):
            tokens.append(NUM_TOKEN)
        elif raw.endswith("'s") and len(raw) > 2:
            tokens.extend((raw[:-2], "'s"))
        else:
            tokens.append(raw)
    return tokens


def clean_corpus(lines: Iterable[str]) -> List[List[str]]:
    """Clean every line and drop the ones that leave no tokens."""
    cleaned = (clean_tokens(line) for line in lines)
    return [tokens for tokens in cleaned if tokens]


def is_word(token: str) -> bool:
    """True for ordinary word tokens, False for markers such as <num> and split-off clitics."""
    return not (token.startswith("<") or token.startswith("'"))
