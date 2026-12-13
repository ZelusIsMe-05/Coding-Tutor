"""Text normalization applied to references and hypotheses before scoring."""

import re
from typing import List

HESITATIONS = frozenset({"uh", "um", "er", "erm", "hmm", "mm"})

_NOT_WORDISH = re.compile(r"[^\w\s'-]")


def scoring_tokens(text: str) -> List[str]:
    """
    Lower-case the text, drop punctuation except apostrophes inside words, split
    hyphenated words into their parts, and remove hesitations such as "uh" and "um".
    """
    cleaned = _NOT_WORDISH.sub(" ", text.lower()).replace("-", " ")
    tokens = (piece.strip("'") for piece in cleaned.split())
    return [token for token in tokens if token and token not in HESITATIONS]
