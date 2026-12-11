"""Character-offset span annotations and the brat standoff format."""

from dataclasses import dataclass


@dataclass(frozen=True, order=True)
class Span:
    """A labelled half-open character range [start, end) of one document.

    Fields are doc, start, end and label; spans sort by document, then start, end and label.
    """

    doc: str
    start: int
    end: int
    label: str

    def __post_init__(self) -> None:
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"invalid span offsets {self.start}-{self.end}")

    @classmethod
    def from_standoff(cls, doc: str, line: str) -> "Span":
        """Parse a brat text-bound line such as 'T3<TAB>PER 10 15<TAB>Anna'.

        Discontinuous fragments ('10 15;20 25') are merged into one covering range.
        """
        _ident, annotation, *_text = line.rstrip("\n").split("\t")
        label, offsets = annotation.split(" ", 1)
        bounds = [int(value) for fragment in offsets.split(";") for value in fragment.split()]
        return cls(doc, min(bounds), max(bounds), label)

    def to_standoff(self, ident: str, text: str) -> str:
        """Render the span as a brat text-bound line, quoting its covered text."""
        return f"{ident}\t{self.label} {self.start} {self.end}\t{text[self.start:self.end]}"

    def __len__(self) -> int:
        return self.end - self.start

    @staticmethod
    def overlap(a: "Span", b: "Span") -> float:
        """Dice overlap of two spans: twice the shared characters divided by the summed lengths.

        Spans of different documents, or spans that share no character, give 0.0.
        """
        if a.doc != b.doc:
            return 0.0
        shared = min(a.end, b.end) - max(a.start, b.start)
        if shared <= 0:
            return 0.0
        return 2 * shared / (len(a) + len(b))
