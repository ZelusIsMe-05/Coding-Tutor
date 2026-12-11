"""Standoff span annotation layers: storage, validation and rendering.

A layer keeps labelled character ranges over a document whose text is stored
elsewhere, in the spirit of brat-style standoff files. Spans may nest but must
never cross each other.
"""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from typing import Dict, Iterable, Iterator, List, NamedTuple, Sequence, TextIO, Tuple


class SpanError(ValueError):
    """Raised for a malformed span, an unknown label, or two crossing spans."""


class Span(NamedTuple):
    """A labelled half-open character range [start, end) of a document."""

    start: int
    end: int
    label: str


def parse_standoff_line(line: str) -> Tuple[str, Span]:
    """Parse one standoff line of the form ``T3<TAB>LABEL START END``."""
    try:
        span_id, body = line.rstrip("\n").split("\t", 1)
        label, start, end = body.split(" ")
        return span_id, Span(int(start), int(end), label)
    except ValueError as exc:
        raise SpanError(f"malformed standoff line: {line!r}") from exc


def _crosses(a: Span, b: Span) -> bool:
    """True when two spans overlap without one containing the other."""
    return a.start < b.start < a.end < b.end or b.start < a.start < b.end < a.end


def _id_number(span_id: str) -> int:
    """Numeric part of a span id such as ``T12``."""
    if not span_id.startswith("T") or not span_id[1:].isdigit():
        raise SpanError(f"invalid span id {span_id!r}")
    return int(span_id[1:])


class SpanLayer:
    """One named annotation layer whose labels come from a fixed tag set."""

    def __init__(self, name: str, tagset: Sequence[str]) -> None:
        if not tagset:
            raise SpanError("a layer needs at least one label")
        self.name = name
        self._tagset: Tuple[str, ...] = tuple(tagset)
        self._spans: Dict[str, Span] = {}
        self._next_id = 1
        self._deferred = 0

    @classmethod
    def from_standoff(cls, name: str, tagset: Sequence[str], lines: Iterable[str]) -> "SpanLayer":
        """Build a layer from standoff lines, keeping their span ids."""
        layer = cls(name, tagset)
        with layer.batch():
            for line in lines:
                if line.strip():
                    span_id, span = parse_standoff_line(line)
                    layer._insert(span_id, span)
        return layer

    def __len__(self) -> int:
        return len(self._spans)

    def __iter__(self) -> Iterator[Span]:
        return iter(self._spans.values())

    @property
    def tagset(self) -> Tuple[str, ...]:
        return self._tagset

    def add(self, start: int, end: int, label: str) -> str:
        """Add a span and return its new id (``T1``, ``T2``, ...)."""
        span_id = f"T{self._next_id}"
        self._insert(span_id, Span(start, end, label))
        return span_id

    def remove(self, span_id: str) -> Span:
        """Remove a span by id and return it."""
        try:
            return self._spans.pop(span_id)
        except KeyError:
            raise SpanError(f"no span with id {span_id!r}") from None

    def get(self, span_id: str) -> Span:
        """Return the span stored under an id."""
        if span_id not in self._spans:
            raise SpanError(f"no span with id {span_id!r}")
        return self._spans[span_id]

    def _insert(self, span_id: str, span: Span) -> None:
        """Validate a span and store it; crossing is checked now unless inside a batch."""
        if span.label not in self._tagset:
            raise SpanError(f"label {span.label!r} is not in the tag set of layer {self.name!r}")
        if not 0 <= span.start < span.end:
            raise SpanError(f"invalid offsets {span.start}..{span.end}")
        if span_id in self._spans:
            raise SpanError(f"duplicate span id {span_id!r}")
        if not self._deferred:
            for other_id, other in self._spans.items():
                if _crosses(span, other):
                    raise SpanError(f"{span_id} would cross {other_id}")
        self._spans[span_id] = span
        self._next_id = max(self._next_id, _id_number(span_id) + 1)

    @contextmanager
    def batch(self) -> Iterator["SpanLayer"]:
        """Defer the crossing check to the end of the block; undo all changes if it fails."""
        saved_spans, saved_next = dict(self._spans), self._next_id
        self._deferred += 1
        try:
            yield self
            if self._deferred == 1:
                self._check_crossing()
        except BaseException:
            self._spans, self._next_id = saved_spans, saved_next
            raise
        finally:
            self._deferred -= 1

    def _check_crossing(self) -> None:
        """Raise SpanError if any two stored spans cross."""
        items = list(self._spans.items())
        for i, (id_a, a) in enumerate(items):
            for id_b, b in items[i + 1:]:
                if _crosses(a, b):
                    raise SpanError(f"{id_a} crosses {id_b}")

    def _reading_order(self) -> List[Span]:
        """Spans sorted by start offset, longer spans first, and, for spans covering
        the same characters, by the position of their label in the tag set."""
        rank = {label: i for i, label in enumerate(self._tagset)}
        return sorted(self._spans.values(), key=lambda s: (s.start, -s.end, rank[s.label]))

    def covering(self, offset: int) -> List[Span]:
        """Spans that contain the character at offset, outermost first."""
        return [s for s in self._reading_order() if s.start <= offset < s.end]

    def label_counts(self) -> Dict[str, int]:
        """Number of spans per label, in tag-set order, zero counts included."""
        counts = dict.fromkeys(self._tagset, 0)
        for span in self._spans.values():
            counts[span.label] += 1
        return counts

    def markup(self, text: str) -> str:
        """
        Renders the document text with the spans of this layer written inline as bracketed annotations: every span becomes `[LABEL covered text]`, and a span nested inside another one appears inside its brackets. Spans are opened in the canonical reading order of the layer, so at the same start offset the longer span is the outer one, and spans that cover exactly the same characters are nested in the order the layer prescribes for them. Spans that end where the next one starts are closed before it opens. Text outside every span is copied unchanged, and a layer without spans returns the text as it is. Raises ValueError if any span ends beyond the end of the text.

        Input-Output Arguments
        :param self: SpanLayer. The annotation layer whose spans are rendered.
        :param text: str. The text of the document the layer annotates.
        :return: str. The text with every span written inline in brackets.
        """
        spans = self._reading_order()
        if any(end > len(text) for _, end, _ in spans):
            raise ValueError("a span ends beyond the end of the text")
        pieces: List[str] = []
        open_ends: List[int] = []
        cursor = 0
        for start, end, label in spans:
            while open_ends and open_ends[-1] <= start:
                closing = open_ends.pop()
                pieces.append(text[cursor:closing] + "]")
                cursor = closing
            pieces.append(f"{text[cursor:start]}[{label} ")
            cursor = start
            open_ends.append(end)
        while open_ends:
            closing = open_ends.pop()
            pieces.append(text[cursor:closing] + "]")
            cursor = closing
        pieces.append(text[cursor:])
        return "".join(pieces)

    def to_standoff(self) -> List[str]:
        """Standoff lines for every span, ordered by the number in their id."""
        ordered = sorted(self._spans.items(), key=lambda item: _id_number(item[0]))
        return [f"{span_id}\t{s.label} {s.start} {s.end}" for span_id, s in ordered]

    def write_standoff(self, stream: TextIO) -> int:
        """Write the standoff lines to an open text stream and return how many were written."""
        lines = self.to_standoff()
        for line in lines:
            stream.write(line + "\n")
        return len(lines)


class LayerStack:
    """Several layers over the same document, addressed by layer name."""

    def __init__(self, layers: Iterable[SpanLayer] = ()) -> None:
        self._layers: Dict[str, SpanLayer] = {}
        for layer in layers:
            self.attach(layer)

    def attach(self, layer: SpanLayer) -> None:
        """Add a layer; layer names must be unique."""
        if layer.name in self._layers:
            raise SpanError(f"layer {layer.name!r} is already attached")
        self._layers[layer.name] = layer

    def __getitem__(self, name: str) -> SpanLayer:
        return self._layers[name]

    def names(self) -> List[str]:
        """Names of the attached layers, in the order they were attached."""
        return list(self._layers)

    @contextmanager
    def editing(self, *names: str) -> Iterator[Tuple[SpanLayer, ...]]:
        """Open a batch on several layers at once and yield them in the order named."""
        layers = tuple(self._layers[name] for name in names)
        with ExitStack() as stack:
            for layer in layers:
                stack.enter_context(layer.batch())
            yield layers
