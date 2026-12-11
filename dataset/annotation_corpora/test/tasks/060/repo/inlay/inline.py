"""Inline span markup: annotations written as `{covered text|LABEL}` inside running text."""

import re
from typing import Iterable, Iterator, List, Tuple

from inlay.registry import Span, SpanRegistry

# One annotation: "{" covered text "|" label "}". The covered text cannot contain braces
# or pipes; a pipe outside an annotation is ordinary text.
INLINE_SPAN = re.compile(r"\{(?P<text>[^{}|]+)\|(?P<label>[A-Za-z][\w-]*)\}")


def plain_text(marked: str) -> str:
    """The text with every annotation replaced by the text it covers."""
    return INLINE_SPAN.sub(lambda match: match.group("text"), marked)


def labels_used(marked: str) -> List[str]:
    """Distinct labels of a marked-up line, upper-cased, in order of first use."""
    labels: List[str] = []
    for match in INLINE_SPAN.finditer(marked):
        label = match.group("label").upper()
        if label not in labels:
            labels.append(label)
    return labels


def iter_inline_spans(doc_id: str, marked: str, registry: SpanRegistry) -> Iterator[Span]:
    """
    Lazily reads one line of inline-annotated text and yields a span for every annotation, in reading order. Annotations use the project's inline markup, and offsets refer to the plain text that remains once all markup is removed (end exclusive). Each span is registered in the given registry at the moment it is yielded, so span ids continue across documents and calls, labels are normalized and counted by the registry, and annotations that are never consumed are never registered. A brace that does not belong to a well-formed annotation raises ValueError when the reader reaches it; spans before it have already been yielded and registered. A line without annotations yields nothing.

    Input-Output Arguments
    :param doc_id: str. Identifier of the document the line belongs to.
    :param marked: str. One line of text with inline annotations.
    :param registry: SpanRegistry. The corpus-wide registry that every span is recorded in.
    :return: Iterator[Span]. The registered spans, one per annotation, in reading order.
    """
    cursor = 0
    removed = 0
    for match in INLINE_SPAN.finditer(marked):
        gap = marked[cursor:match.start()]
        if "{" in gap or "}" in gap:
            raise ValueError(f"unbalanced brace in {doc_id!r} before offset {match.start()}")
        text = match.group("text")
        start = match.start() - removed
        removed += len(match.group(0)) - len(text)
        yield registry.register(doc_id, match.group("label"), start, start + len(text), text)
        cursor = match.end()
    tail = marked[cursor:]
    if "{" in tail or "}" in tail:
        raise ValueError(f"unbalanced brace in {doc_id!r} after offset {cursor}")


def read_corpus(documents: Iterable[Tuple[str, str]], registry: SpanRegistry) -> Iterator[Span]:
    """Spans of many (doc_id, marked line) pairs, one document after the other."""
    for doc_id, marked in documents:
        yield from iter_inline_spans(doc_id, marked, registry)


def to_markup(text: str, spans: Iterable[Span]) -> str:
    """Re-insert non-overlapping spans into plain text as inline annotations."""
    pieces: List[str] = []
    cursor = 0
    for span in sorted(spans, key=lambda s: s.start):
        pieces.append(text[cursor:span.start])
        pieces.append("{" + text[span.start:span.end] + "|" + span.label + "}")
        cursor = span.end
    pieces.append(text[cursor:])
    return "".join(pieces)


def concordance_lines(text: str, spans: Iterable[Span], width: int = 10) -> List[str]:
    """Keyword-in-context lines for spans: left context, [covered text], right context."""
    lines = []
    for span in sorted(spans, key=lambda s: (s.start, s.end)):
        left = text[max(0, span.start - width):span.start].rjust(width)
        right = text[span.end:span.end + width].ljust(width)
        lines.append(f"{left}[{text[span.start:span.end]}]{right}")
    return lines
