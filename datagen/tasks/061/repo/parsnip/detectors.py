"""Detectors for spans that must reach the tokenizer's output in one piece."""

import re
from typing import Dict, Iterable, List, Pattern, Tuple

# A span record is a plain tuple laid out as (offset, length, label): the index of
# its first character, how many characters it covers, and the detector label.
# The exporters and the tokenizer index into it, so keep this order stable.
SpanRecord = Tuple[int, int, str]

DETECTORS: Dict[str, Pattern[str]] = {
    "url": re.compile(r"(?:https?://|www\.)[^\s<>\"']*[^\s<>\"'.,;:!?)\]]"),
    "email": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"),
    "mention": re.compile(r"@\w+"),
    "hashtag": re.compile(r"#\w+"),
    "time": re.compile(r"\b\d{1,2}:\d\d(?:\s?[ap]m)?\b", re.IGNORECASE),
    "number": re.compile(r"\d+(?:[.,]\d+)*"),
    "year": re.compile(r"\b(?:1[89]|20)\d\d\b"),
}


def find_spans(text: str, labels: Iterable[str]) -> List[SpanRecord]:
    """Run the named detectors over text and return (offset, length, label) records.

    Records come detector by detector in the order of labels, left to right within
    one detector; overlapping matches of different detectors are all reported.
    """
    records: List[SpanRecord] = []
    for label in labels:
        for match in DETECTORS[label].finditer(text):
            records.append((match.start(), match.end() - match.start(), label))
    return records


def known_labels() -> Tuple[str, ...]:
    """Return every detector label in registration order."""
    return tuple(DETECTORS)
