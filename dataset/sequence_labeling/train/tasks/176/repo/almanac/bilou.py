"""BILOU span tags as emitted by almanac's tagger.

Each token gets B- (first token of a span), I- (inside), L- (last token), U- (a span of
one token) or O (outside any span); the part after the dash is the span label.
"""

from typing import List, Optional, Sequence, Tuple

Span = Tuple[str, int, int]
PREFIXES = ("B", "I", "L", "U")


def split_tag(tag: str) -> Tuple[str, str]:
    """Split 'B-DATE' into ('B', 'DATE'); the outside tag 'O' gives ('O', '')."""
    if tag == "O":
        return "O", ""
    prefix, sep, label = tag.partition("-")
    if not sep or prefix not in PREFIXES or not label:
        raise ValueError(f"malformed BILOU tag {tag!r}")
    return prefix, label


def decode_spans(tags: Sequence[str]) -> List[Span]:
    """Decode BILOU tags into (label, start, end) spans with an exclusive end, in text order.

    A U- tag is a one-token span and an L- tag closes the open span. An I- or L- tag that
    does not continue an open span of the same label opens a new span, so damaged tagger
    output still yields spans.
    """
    spans: List[Span] = []
    open_label: Optional[str] = None
    start = 0
    for i, tag in enumerate(tags):
        prefix, label = split_tag(tag)
        continues = prefix in ("I", "L") and label == open_label
        if not continues:
            if open_label is not None:
                spans.append((open_label, start, i))
            open_label = None
            if prefix != "O":
                open_label, start = label, i
        if prefix in ("L", "U") and open_label is not None:
            spans.append((open_label, start, i + 1))
            open_label = None
    if open_label is not None:
        spans.append((open_label, start, len(tags)))
    return spans


def encode_spans(spans: Sequence[Span], length: int) -> List[str]:
    """Write (label, start, end) spans back as BILOU tags for a sentence of the given length."""
    tags = ["O"] * length
    for label, start, end in spans:
        if not 0 <= start < end <= length:
            raise ValueError(f"span {(label, start, end)} does not fit in {length} tokens")
        if end - start == 1:
            tags[start] = f"U-{label}"
            continue
        tags[start] = f"B-{label}"
        for i in range(start + 1, end - 1):
            tags[i] = f"I-{label}"
        tags[end - 1] = f"L-{label}"
    return tags
