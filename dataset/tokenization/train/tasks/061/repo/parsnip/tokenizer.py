"""Rule-based tokenizer that keeps addresses, handles, times and numbers in one piece."""

import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from parsnip.detectors import DETECTORS, find_spans

# When two detectors claim exactly the same characters, the lower rank wins.
LABEL_PRIORITY: Dict[str, int] = {
    "url": 0,
    "email": 1,
    "time": 2,
    "year": 3,
    "mention": 4,
    "hashtag": 5,
    "number": 6,
}

WORD = "word"
PUNCT = "punct"

# Words keep inner apostrophes and hyphens; a run of one repeated punctuation
# mark ("...", "!!") is a single token.
_PLAIN_RE = re.compile(r"\w+(?:['’-]\w+)*|([^\w\s])\1*")

_ATTACH_LEFT = frozenset({".", ",", ";", ":", "!", "?", ")", "]", "..."})


def split_plain(chunk: str) -> List[Tuple[str, str]]:
    """Split text that holds no protected span into (token, label) pairs.

    Words keep inner apostrophes and hyphens ("can't", "well-known") and are
    labelled "word"; a run of one repeated punctuation mark ("...", "!!") is a
    single "punct" token, while different marks ("?!") are separate tokens.
    """
    return [(m.group(0), PUNCT if m.group(1) else WORD) for m in _PLAIN_RE.finditer(chunk)]


class Tokenizer:
    """Tokenizer that protects selected kinds of span from being split."""

    def __init__(self, protect: Optional[Iterable[str]] = None) -> None:
        labels = tuple(DETECTORS) if protect is None else tuple(protect)
        unknown = [label for label in labels if label not in DETECTORS]
        if unknown:
            raise ValueError(f"unknown detector label(s): {', '.join(unknown)}")
        self._protect: Tuple[str, ...] = labels

    @classmethod
    def from_spec(cls, spec: str) -> "Tokenizer":
        """Build a tokenizer from a comma-separated label list such as "url, email"; "*" means all."""
        spec = spec.strip()
        if spec == "*":
            return cls()
        return cls(part.strip() for part in spec.split(",") if part.strip())

    def protects(self, label: str) -> bool:
        """Return True if spans with this label are kept whole."""
        return label in self._protect

    def annotate(self, text: str) -> List[Tuple[str, str]]:
        """
        Splits raw text into labelled tokens while keeping protected spans, such as web addresses, e-mail addresses, clock times or numbers, in one piece. Only the kinds of span this tokenizer was configured to protect are detected. When detected spans overlap, the span that starts first wins; among spans that start at the same character the longer one wins, and if they also have the same length, the label the package ranks higher wins. Any span that overlaps a span already kept is dropped. The plain text between kept spans is split into word and punctuation tokens with the package's ordinary plain-text rules. Empty or blank text gives an empty list.

        Input-Output Arguments
        :param self: Tokenizer. An instance of the Tokenizer class that knows which kinds of span it protects.
        :param text: str. The raw text to tokenize.
        :return: List[Tuple[str, str]]. (token, label) pairs in text order. A protected span carries the label of the detector that found it; plain tokens are labelled "word" or "punct".
        """
        candidates = sorted(
            find_spans(text, self._protect),
            key=lambda record: (record[0], -record[1], LABEL_PRIORITY[record[2]]),
        )
        pairs: List[Tuple[str, str]] = []
        cursor = 0
        for offset, length, label in candidates:
            if offset < cursor:
                continue
            pairs.extend(split_plain(text[cursor:offset]))
            pairs.append((text[offset:offset + length], label))
            cursor = offset + length
        pairs.extend(split_plain(text[cursor:]))
        return pairs

    def tokens(self, text: str) -> List[str]:
        """Return only the token strings of the annotated text."""
        return [token for token, _ in self.annotate(text)]

    def label_counts(self, text: str) -> Counter:
        """Count how many tokens of each label the text produces."""
        return Counter(label for _, label in self.annotate(text))

    def protected(self, text: str) -> List[str]:
        """Return the protected spans of the text in order, without the plain tokens."""
        return [token for token, label in self.annotate(text) if label not in (WORD, PUNCT)]


def join_tokens(tokens: Sequence[str]) -> str:
    """Rebuild readable text from tokens, attaching closing punctuation to the token before it."""
    out = ""
    for token in tokens:
        if out and token not in _ATTACH_LEFT and not out.endswith(("(", "[")):
            out += " "
        out += token
    return out
