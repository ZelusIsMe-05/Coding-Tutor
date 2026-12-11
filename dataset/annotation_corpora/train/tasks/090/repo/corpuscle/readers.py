"""Annotation file readers, registered by format name."""

from __future__ import annotations

import re
from typing import Callable, Collection, Dict, Iterable, List, Optional, Tuple

from corpuscle.spans import Span
from corpuscle.validation import AnnotationError, check_span

Problem = Tuple[int, str]
READERS: Dict[str, Callable[..., Tuple[List[Span], List[Problem]]]] = {}

_TEXT_BOUND = re.compile(r"^(T\d+)\t(\S+) (\d+) (\d+)\t(.*)$")


def reader(fmt: str) -> Callable:
    """Register the decorated function as the reader for the annotation format `fmt`."""
    def register(func: Callable) -> Callable:
        READERS[fmt] = func
        return func
    return register


def _parse_line(line: str) -> Optional[Tuple[str, str, int, int, str]]:
    """Split a text-bound standoff line into (ident, label, start, end, covered).
    Returns None for any other line; raises AnnotationError S00 when it is malformed."""
    line = line.rstrip("\r\n")
    if not line.startswith("T"):
        return None
    match = _TEXT_BOUND.match(line)
    if match is None:
        raise AnnotationError("S00", f"malformed text-bound annotation {line!r}")
    ident, label, start, end, covered = match.groups()
    return ident, label, int(start), int(end), covered


@reader("brat")
@reader("standoff")
def read_standoff(text: str, lines: Iterable[str],
                  tagset: Collection[str]) -> Tuple[List[Span], List[Problem]]:
    """
    Reads the text-bound annotations of one document from a standoff annotation file, where each such line holds an id starting with T, a tab, the label with its start and end character offsets, a tab, and the covered text. Blank lines and lines holding other kinds of annotation, such as relations or notes, are skipped, but every line counts for numbering, starting at 1. Each text-bound annotation is checked with the project's standard span validation against the document text and the tag set. An annotation that is malformed or invalid does not stop reading: it is reported as a problem made of its line number and the project's error code. Valid annotations become spans that keep their annotation id.

    Input-Output Arguments
    :param text: str. The full text of the annotated document.
    :param lines: Iterable[str]. The lines of the standoff file, with or without line endings.
    :param tagset: Collection[str]. The labels allowed in this corpus.
    :return: Tuple[List[Span], List[Tuple[int, str]]]. The valid spans sorted by position, and the (line number, error code) problems in file order.
    """
    spans: List[Span] = []
    problems: List[Tuple[int, str]] = []
    for line_no, line in enumerate(lines, start=1):
        try:
            parsed = _parse_line(line)
            if parsed is None:
                continue
            ident, label, start, end, covered = parsed
            check_span(text, start, end, label, covered, tagset)
        except AnnotationError as err:
            problems.append((line_no, err.code))
            continue
        spans.append(Span(start, end, label, ident))
    spans.sort()
    return spans, problems


def write_standoff(text: str, spans: Iterable[Span]) -> List[str]:
    """Format spans as text-bound standoff lines, numbering spans without an id."""
    lines = []
    for n, span in enumerate(sorted(spans), start=1):
        ident = span.ident or f"T{n}"
        lines.append(f"{ident}\t{span.label} {span.start} {span.end}\t{text[span.start:span.end]}")
    return lines


def load(fmt: str, text: str, lines: Iterable[str],
         tagset: Collection[str]) -> Tuple[List[Span], List[Problem]]:
    """Read annotations with the reader registered for `fmt` (KeyError if there is none)."""
    return READERS[fmt](text, lines, tagset)
