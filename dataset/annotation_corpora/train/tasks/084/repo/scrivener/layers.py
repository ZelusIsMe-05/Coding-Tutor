"""Span annotation layers: labelled character spans over the text of one document.

Every problem is reported as an AnnotationError carrying a stable code. The
review tools and the corpus server match on these codes, so they must not change.
"""

import re
from collections import Counter
from dataclasses import dataclass, replace
from typing import Dict, FrozenSet, Iterable, Iterator, List, Mapping, Tuple

ERR_BAD_TAG_NAME = "ANN-102"
ERR_UNKNOWN_LABEL = "ANN-201"
ERR_BAD_OFFSETS = "ANN-301"
ERR_NO_SUCH_SPAN = "ANN-404"

_TAG_NAME_RE = re.compile(r"[A-Z][A-Z0-9]*(?:[-_][A-Z0-9]+)*")


class AnnotationError(Exception):
    """An invalid annotation operation, identified by a stable error code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def check_tag_name(tag: str) -> str:
    """Return tag if it is a well-formed tag name, else raise AnnotationError ANN-102.

    A tag name is an upper-case letter followed by upper-case letters or digits,
    optionally in groups joined by single '-' or '_' characters (e.g. PER, B-LOC, GPE_2).
    """
    if not isinstance(tag, str) or not _TAG_NAME_RE.fullmatch(tag):
        raise AnnotationError(ERR_BAD_TAG_NAME, f"malformed tag name {tag!r}")
    return tag


@dataclass(frozen=True, order=True)
class Span:
    """A labelled, half-open character range [start, end) of a document."""

    start: int
    end: int
    label: str

    @property
    def length(self) -> int:
        return self.end - self.start

    def overlaps(self, other: "Span") -> bool:
        """True if the two spans share at least one character."""
        return self.start < other.end and other.start < self.end


class SpanLayer:
    """One annotator's spans over a document, restricted to a closed tag set."""

    def __init__(self, name: str, text: str, tagset: Iterable[str]) -> None:
        self.name = name
        self._text = text
        self._tagset: FrozenSet[str] = frozenset({check_tag_name(tag) for tag in tagset})
        self._spans: Dict[int, Span] = {}
        self._next_id = 1

    # -- validation -------------------------------------------------------

    def _require_label(self, label: str) -> None:
        """Raise AnnotationError ANN-201 naming the label and the layer if label is outside the tag set."""
        if label not in self._tagset:
            raise AnnotationError(
                ERR_UNKNOWN_LABEL,
                f"label {label!r} is not in the tag set of layer {self.name!r}",
            )

    def _require_offsets(self, start: int, end: int) -> None:
        """Raise AnnotationError ANN-301 unless 0 <= start < end <= len(text)."""
        if not 0 <= start < end <= len(self._text):
            raise AnnotationError(
                ERR_BAD_OFFSETS,
                f"offsets ({start}, {end}) are invalid for a text of length {len(self._text)}",
            )

    def _require_span(self, span_id: int) -> Span:
        """Return the span with this id or raise AnnotationError ANN-404."""
        try:
            return self._spans[span_id]
        except KeyError:
            raise AnnotationError(ERR_NO_SUCH_SPAN, f"layer {self.name!r} has no span {span_id}") from None

    # -- editing ----------------------------------------------------------

    def add(self, start: int, end: int, label: str) -> int:
        """Add a span and return its id. Ids are never reused within a layer."""
        self._require_offsets(start, end)
        self._require_label(label)
        span_id = self._next_id
        self._spans[span_id] = Span(start, end, label)
        self._next_id += 1
        return span_id

    def remove(self, span_id: int) -> Span:
        """Delete a span and return it."""
        span = self._require_span(span_id)
        del self._spans[span_id]
        return span

    def set_label(self, span_id: int, label: str) -> None:
        """Give one existing span a different label from the tag set."""
        span = self._require_span(span_id)
        self._require_label(label)
        self._spans[span_id] = replace(span, label=label)

    # -- reading ----------------------------------------------------------

    @property
    def tagset(self) -> FrozenSet[str]:
        return self._tagset

    def __len__(self) -> int:
        return len(self._spans)

    def __iter__(self) -> Iterator[Span]:
        """Spans in document order (by start, then end, then label)."""
        return iter(sorted(self._spans.values()))

    def __getitem__(self, span_id: int) -> Span:
        return self._require_span(span_id)

    def covered_text(self, span_id: int) -> str:
        """The piece of the document text that a span covers."""
        span = self._require_span(span_id)
        return self._text[span.start:span.end]

    def spans_at(self, offset: int) -> List[Span]:
        """All spans that cover the character at offset, in document order."""
        return [span for span in self if span.start <= offset < span.end]

    def label_counts(self) -> Dict[str, int]:
        """Number of spans per label; labels of the tag set without spans count 0."""
        counts = Counter(span.label for span in self._spans.values())
        return {tag: counts.get(tag, 0) for tag in sorted(self._tagset)}

    # -- tag set maintenance ------------------------------------------------

    def relabel(self, mapping: Mapping[str, str]) -> Dict[str, int]:
        """
        Renames labels across the whole layer with a mapping from old label to new label, for example to merge fine-grained tags into coarser ones. The mapping is validated entry by entry, in its own order, before anything changes: each old label must belong to the layer's tag set and each new label must be a well-formed tag name. The first invalid entry raises the project's annotation error with the code and message used everywhere else in the layer for that problem, and the layer is left untouched. Otherwise every span whose label is a key of the mapping gets the corresponding new label (span ids are kept), and the tag set becomes the old tag set with every mapped label replaced by its new label. An empty mapping changes nothing.

        Input-Output Arguments
        :param self: SpanLayer. The layer whose spans and tag set are rewritten.
        :param mapping: Mapping[str, str]. Old label to new label. Several old labels may map to the same new label.
        :return: Dict[str, int]. For every new label of the mapping, the number of spans that were rewritten to it (0 when no span had one of its old labels).
        """
        for old, new in mapping.items():
            self._require_label(old)
            check_tag_name(new)
        renamed = Counter(mapping[span.label] for span in self._spans.values() if span.label in mapping)
        self._spans = {
            span_id: replace(span, label=mapping.get(span.label, span.label))
            for span_id, span in self._spans.items()
        }
        self._tagset = frozenset({mapping.get(tag, tag) for tag in self._tagset})
        return {new: renamed.get(new, 0) for new in mapping.values()}

    def drop_label(self, label: str) -> int:
        """Remove a label from the tag set together with all its spans; return how many spans went."""
        self._require_label(label)
        doomed = [span_id for span_id, span in self._spans.items() if span.label == label]
        for span_id in doomed:
            del self._spans[span_id]
        self._tagset = self._tagset - {label}
        return len(doomed)

    def to_rows(self) -> List[Tuple[int, int, str, str]]:
        """Export spans as (start, end, label, covered text) rows in document order."""
        return [(span.start, span.end, span.label, self._text[span.start:span.end]) for span in self]


def exact_match_f1(gold: SpanLayer, other: SpanLayer) -> float:
    """F1 of the spans two layers agree on exactly (same offsets and label).

    Two empty layers agree perfectly and score 1.0.
    """
    gold_spans = set(gold)
    other_spans = set(other)
    if not gold_spans and not other_spans:
        return 1.0
    shared = len(gold_spans & other_spans)
    if shared == 0:
        return 0.0
    precision = shared / len(other_spans)
    recall = shared / len(gold_spans)
    return 2 * precision * recall / (precision + recall)
