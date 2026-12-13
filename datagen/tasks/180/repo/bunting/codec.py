"""Conversion between BIO (IOB2) tag sequences and labelled entity spans."""

from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

# (label, start, end) with ``end`` exclusive, counted in tokens.
Span = Tuple[str, int, int]


class SpanCodec:
    """Decodes and encodes BIO tags for a fixed set of entity labels.

    Entity tags look like ``B-PER`` and ``I-PER``. The outside tag is configurable,
    because some corpora write it as ``O`` and others as ``_`` or ``-``.
    """

    PREFIXES = ("B", "I")

    def __init__(self, labels: Iterable[str], outside: str = "O") -> None:
        self._labels = frozenset(labels)
        self._outside = outside
        if not self._labels:
            raise ValueError("a codec needs at least one entity label")

    @classmethod
    def from_tagset(cls, tagset: Iterable[str]) -> "SpanCodec":
        """Build a codec from a tag inventory such as ['O', 'B-PER', 'I-PER'].

        The single tag that has no B-/I- prefix becomes the outside tag.
        """
        labels, outside = set(), []
        for tag in tagset:
            prefix, label = cls.split_tag(tag)
            if prefix in cls.PREFIXES and label:
                labels.add(label)
            else:
                outside.append(tag)
        if len(outside) != 1:
            raise ValueError(f"expected exactly one outside tag, found {outside}")
        return cls(labels, outside=outside[0])

    @staticmethod
    def split_tag(tag: str) -> Tuple[str, str]:
        """Split 'B-WORK-OF-ART' into ('B', 'WORK-OF-ART'); a tag without '-' gives (tag, '')."""
        prefix, _, label = tag.partition("-")
        return prefix, label

    @staticmethod
    def make_tag(prefix: str, label: str) -> str:
        """Inverse of split_tag."""
        return f"{prefix}-{label}"

    @property
    def labels(self) -> List[str]:
        """The entity labels this codec accepts, sorted."""
        return sorted(self._labels)

    def _check_tag(self, tag: str, position: int) -> Tuple[str, str]:
        """Return (prefix, label) of an entity tag, or raise ValueError with a coded message.

        E101: the tag is not B-<label> or I-<label>. E102: the label is not in the codec.
        """
        prefix, label = self.split_tag(tag)
        if prefix not in self.PREFIXES or not label:
            raise ValueError(f"E101 malformed tag {tag!r} at position {position}")
        if label not in self._labels:
            raise ValueError(f"E102 unknown label {label!r} at position {position}")
        return prefix, label

    def extract_spans(self, tags: Sequence[str]) -> List[Span]:
        """
        Reads the entity spans encoded by a BIO tag sequence. A span starts at a B- tag, and also at an I- tag that does not continue an open span of the same label (lenient decoding); it ends before the next outside tag, the next B- tag, or the next tag with a different label. Tags equal to this codec's outside tag belong to no span. Every other tag is validated in order, and the first malformed tag or tag with a label the codec does not know raises the codec's standard tag-validation ValueError.

        Input-Output Arguments
        :param self: SpanCodec. The codec that defines the outside tag and the known entity labels.
        :param tags: Sequence[str]. One tag per token.
        :return: List[Tuple[str, int, int]]. The spans as (label, start, end) tuples, with end exclusive, in order of their start.
        """
        spans = []
        label, start = None, 0
        for position, tag in enumerate(tags):
            if tag == self._outside:
                prefix, tag_label = "", None
            else:
                prefix, tag_label = self._check_tag(tag, position)
            if label is not None and (tag_label != label or prefix == "B"):
                spans.append((label, start, position))
                label = None
            if tag_label is not None and label is None:
                label, start = tag_label, position
        if label is not None:
            spans.append((label, start, len(tags)))
        return spans

    def to_tags(self, spans: Iterable[Span], length: int) -> List[str]:
        """Encode spans as a BIO sequence of the given length; overlapping spans are rejected."""
        tags = [self._outside] * length
        for label, start, end in sorted(spans, key=lambda s: s[1]):
            if label not in self._labels:
                raise ValueError(f"E102 unknown label {label!r} at position {start}")
            if not 0 <= start < end <= length:
                raise ValueError(f"span {(label, start, end)} does not fit {length} tokens")
            if any(tag != self._outside for tag in tags[start:end]):
                raise ValueError(f"span {(label, start, end)} overlaps another span")
            tags[start] = self.make_tag("B", label)
            for i in range(start + 1, end):
                tags[i] = self.make_tag("I", label)
        return tags

    def repair(self, tags: Sequence[str]) -> List[str]:
        """Rewrite a sequence into strict BIO, turning span-opening I- tags into B- tags."""
        return self.to_tags(self.extract_spans(tags), len(tags))

    def label_counts(self, sequences: Iterable[Sequence[str]]) -> Dict[str, int]:
        """Number of spans per label over many tag sequences."""
        counts: Counter = Counter()
        for tags in sequences:
            counts.update(label for label, _, _ in self.extract_spans(tags))
        return dict(counts)
