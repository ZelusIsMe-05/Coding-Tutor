"""Documents with layered span annotations, and corpora of such documents."""

from collections import Counter
from typing import Dict, Iterable, Iterator, List, Sequence, Tuple

from annotary.spans import Span
from annotary.tagsets import get_tagset

Token = Tuple[int, int, str]


class Document:
    """A text with named layers of labelled spans, for example one layer per annotator.

    The document remembers, by name, the tag set that its source annotations use.
    """

    def __init__(self, doc_id: str, text: str, tagset: str = "conll2003") -> None:
        if not doc_id:
            raise ValueError("doc_id must not be empty")
        get_tagset(tagset)  # fail early on an unregistered tag set
        self.doc_id = doc_id
        self._text = text
        self._tagset = tagset
        self._layers: Dict[str, List[Span]] = {}

    def __repr__(self) -> str:
        return f"Document({self.doc_id!r}, {len(self._text)} chars, layers={self.layer_names()})"

    @property
    def text(self) -> str:
        return self._text

    @property
    def tagset_name(self) -> str:
        """Name (or alias) of the tag set used by the document's source annotations."""
        return self._tagset

    def layer_names(self) -> List[str]:
        """Names of the annotation layers, sorted."""
        return sorted(self._layers)

    def layer(self, name: str) -> List[Span]:
        """A copy of the spans of a layer, in span order; empty for an unknown layer."""
        return list(self._layers.get(name, []))

    def covered_text(self, span: Span) -> str:
        """The document text under a span."""
        return self._text[span.start:span.end]

    def add_span(self, layer: str, start: int, end: int, label: str) -> Span:
        """Add one span with an already canonical label to a layer, keeping the layer sorted."""
        if end > len(self._text):
            raise ValueError(f"span end {end} lies beyond a text of length {len(self._text)}")
        span = Span(start, end, label)
        spans = self._layers.setdefault(layer, [])
        if span not in spans:
            spans.append(span)
            spans.sort()
        return span

    def import_bio(self, layer: str, tokens: Sequence[Token]) -> List[Span]:
        """
        Imports token-level BIO tags, as produced by a sequence tagger, into a span layer of the document. Each token comes with its character offsets and a tag that is either "O" or "B-"/"I-" followed by a label code of the document's tag set; codes are translated into canonical labels through that tag set, and an unknown code raises the tag set's own error. A "B-" tag always starts a new span; an "I-" tag continues the running span when it has the same canonical label and starts a new span otherwise. The tokens of one span are joined into a single span covering all of them, gaps included. Spans that the layer already contains are not added again. The layer is created if needed and is kept in span order. Raises ValueError for a token that ends beyond the document text or for a malformed tag.

        Input-Output Arguments
        :param self: Document. The document whose text, tag set and annotation layers are used.
        :param layer: str. The name of the layer that receives the spans.
        :param tokens: Sequence[Tuple[int, int, str]]. One (start, end, tag) triple per token, in text order.
        :return: List[Span]. The spans that were newly added to the layer, in span order.
        """
        tagset = get_tagset(self._tagset)
        finished = []
        current = None
        for start, end, tag in tokens:
            if end > len(self._text):
                raise ValueError(f"token [{start}, {end}) lies beyond the document text")
            if tag == "O":
                if current is not None:
                    finished.append(current)
                current = None
                continue
            prefix, _, code = tag.partition("-")
            if prefix not in ("B", "I") or not code:
                raise ValueError(f"malformed BIO tag {tag!r}")
            piece = Span(start, end, tagset.resolve(code))
            if prefix == "I" and current is not None and current.label == piece.label:
                current = current + piece
            else:
                if current is not None:
                    finished.append(current)
                current = piece
        if current is not None:
            finished.append(current)
        spans = self._layers.setdefault(layer, [])
        added = []
        for span in finished:
            if span not in spans:
                spans.append(span)
                added.append(span)
        spans.sort()
        return sorted(added)

    def to_bio(self, layer: str, tokens: Sequence[Tuple[int, int]]) -> List[str]:
        """Encode a layer back into canonical B-/I-/O tags for the given token offsets."""
        tags = []
        spans = self._layers.get(layer, [])
        for start, end in tokens:
            tag = "O"
            for span in spans:
                if span.start <= start and end <= span.end:
                    tag = ("B-" if start == span.start else "I-") + span.label
                    break
            tags.append(tag)
        return tags

    def drop_layer(self, name: str) -> None:
        """Remove a layer; unknown names are ignored."""
        self._layers.pop(name, None)

    def label_counts(self, layer: str) -> Counter:
        """How many spans of each label a layer holds."""
        return Counter(span.label for span in self._layers.get(layer, []))

    def overlapping(self, layer: str, span: Span) -> List[Span]:
        """Spans of a layer that share at least one character with `span`."""
        return [other for other in self._layers.get(layer, []) if other.overlaps(span)]


class Corpus:
    """An ordered collection of documents addressed by id."""

    def __init__(self, documents: Iterable[Document] = ()) -> None:
        self._docs: Dict[str, Document] = {}
        for doc in documents:
            self.add(doc)

    def add(self, doc: Document) -> None:
        """Append a document; ids must be unique within the corpus."""
        if doc.doc_id in self._docs:
            raise ValueError(f"duplicate document id {doc.doc_id!r}")
        self._docs[doc.doc_id] = doc

    def __getitem__(self, doc_id: str) -> Document:
        return self._docs[doc_id]

    def __iter__(self) -> Iterator[Document]:
        return iter(self._docs.values())

    def __len__(self) -> int:
        return len(self._docs)

    def label_totals(self, layer: str) -> Counter:
        """Label counts of one layer summed over every document."""
        total: Counter = Counter()
        for doc in self:
            total += doc.label_counts(layer)
        return total

    def agreement(self, layer_a: str, layer_b: str) -> float:
        """Exact-match F1 between two layers over the whole corpus (1.0 when both are empty)."""
        matched = size_a = size_b = 0
        for doc in self:
            spans_a, spans_b = set(doc.layer(layer_a)), set(doc.layer(layer_b))
            matched += len(spans_a & spans_b)
            size_a += len(spans_a)
            size_b += len(spans_b)
        if size_a + size_b == 0:
            return 1.0
        return 2 * matched / (size_a + size_b)

    def keyword_in_context(self, word: str, width: int = 20) -> List[str]:
        """One line per occurrence of `word`, padded with `width` characters of context per side."""
        lines = []
        for doc in self:
            text = doc.text
            start = text.find(word)
            while start >= 0:
                left = text[max(0, start - width):start].rjust(width)
                right = text[start + len(word):start + len(word) + width].ljust(width)
                lines.append(f"{left}[{word}]{right}")
                start = text.find(word, start + 1)
        return lines
