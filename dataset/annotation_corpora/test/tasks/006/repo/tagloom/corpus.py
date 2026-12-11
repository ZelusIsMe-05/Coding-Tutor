"""Span-annotated corpus with an ordered tag set and a JSON interchange format."""

import json
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

from tagloom.metrics import span_f1

Span = Tuple[int, int, str, str]  # (start, end, label, annotator); end is exclusive


class UnknownLabel(KeyError):
    """Raised when a label is neither in the tag set nor a known alias."""


class SpanCorpus:
    """Documents plus span annotations from several annotators over one tag set.

    The tag set is ordered: a label's position is its display priority.
    """

    FORMAT = "tagloom-spans/2"

    def __init__(self, tagset: Iterable[str], aliases: Optional[Dict[str, str]] = None) -> None:
        self._tagset: List[str] = [tag.upper() for tag in tagset]
        self._aliases: Dict[str, str] = {k.upper(): v.upper() for k, v in (aliases or {}).items()}
        self._texts: Dict[str, str] = {}
        self._spans: Dict[str, List[Span]] = {}

    def add_document(self, doc_id: str, text: str) -> None:
        """Register a document; it starts without spans."""
        if doc_id in self._texts:
            raise ValueError(f"duplicate document id {doc_id!r}")
        self._texts[doc_id] = text
        self._spans[doc_id] = []

    def _canonical_label(self, label: str) -> str:
        """Strip and upper-case a label, resolve aliases, and raise UnknownLabel if it is not in the tag set."""
        key = label.strip().upper()
        key = self._aliases.get(key, key)
        if key not in self._tagset:
            raise UnknownLabel(label)
        return key

    def _order_key(self, span: Span) -> Tuple[int, int, int, str]:
        """Canonical span order: by start, longer spans first, then tag-set position, then annotator."""
        start, end, label, annotator = span
        return (start, -end, self._tagset.index(label), annotator)

    def spans(self, doc_id: str, annotator: Optional[str] = None) -> List[Span]:
        """Spans of a document in stored order, optionally only those of one annotator."""
        return [span for span in self._spans[doc_id] if annotator is None or span[3] == annotator]

    def dumps(self) -> str:
        """Serialize every document and its spans to the interchange JSON format."""
        documents = [
            {
                "id": doc_id,
                "text": text,
                "spans": [
                    {"start": start, "end": end, "label": label, "annotator": annotator}
                    for start, end, label, annotator in self._spans[doc_id]
                ],
            }
            for doc_id, text in self._texts.items()
        ]
        payload = {"format": self.FORMAT, "tagset": self._tagset, "documents": documents}
        return json.dumps(payload, ensure_ascii=False)

    def merge_json(self, payload: str) -> int:
        """
        Merges spans from an interchange JSON document, such as one exported by another copy of this corpus, and returns how many new spans were added. The payload is an object whose "format" must be the corpus's own interchange format and whose "documents" list holds objects with "id", "text" and "spans"; each span has "start", "end" (exclusive), "label" and "annotator". Labels are resolved the same way as everywhere else in the corpus, so aliases and other capitalizations are accepted. A span identical to one already stored, or listed twice, is added only once, and afterwards each document's spans are kept in the corpus's canonical span order. A foreign format, a document text that differs from the stored one, or offsets that do not satisfy 0 <= start < end <= len(text) raise ValueError; a document id the corpus does not have raises KeyError; a label outside the tag set raises the corpus's unknown-label error. Everything is validated before anything is stored, so after any error the corpus is unchanged.

        Input-Output Arguments
        :param self: SpanCorpus. The corpus that holds the documents, the tag set and the stored spans.
        :param payload: str. The JSON text to merge.
        :return: int. The number of spans that were not stored before.
        """
        data = json.loads(payload)
        if data.get("format") != self.FORMAT:
            raise ValueError(f"unsupported interchange format {data.get('format')!r}")
        pending = []
        for document in data["documents"]:
            doc_id = document["id"]
            text = self._texts[doc_id]
            if document["text"] != text:
                raise ValueError(f"text of document {doc_id!r} does not match the corpus")
            for item in document["spans"]:
                start, end = item["start"], item["end"]
                if not 0 <= start < end <= len(text):
                    raise ValueError(f"span {start}-{end} lies outside document {doc_id!r}")
                label = self._canonical_label(item["label"])
                pending.append((doc_id, (start, end, label, item["annotator"])))
        added = 0
        for doc_id, span in pending:
            stored = self._spans[doc_id]
            if span not in stored:
                stored.append(span)
                added += 1
        for doc_id in {doc_id for doc_id, _ in pending}:
            self._spans[doc_id].sort(key=self._order_key)
        return added

    def agreement(self, first: str, second: str) -> float:
        """Exact-match F1 between the spans of two annotators over all documents."""
        def marked(annotator: str) -> set:
            return {
                (doc_id, start, end, label)
                for doc_id, spans in self._spans.items()
                for start, end, label, who in spans
                if who == annotator
            }

        return span_f1(marked(first), marked(second))

    def concordance(self, label: str, width: int = 15) -> Iterator[str]:
        """Yield keyword-in-context lines "left [span] right" for every span with the label."""
        wanted = self._canonical_label(label)
        for doc_id, spans in self._spans.items():
            text = self._texts[doc_id]
            for start, end, span_label, _ in spans:
                if span_label == wanted:
                    left = text[max(0, start - width):start]
                    right = text[end:end + width]
                    yield f"{left}[{text[start:end]}]{right}"

    def label_counts(self) -> Dict[str, int]:
        """Number of spans per label, listed in tag-set order (labels without spans included)."""
        counts = {tag: 0 for tag in self._tagset}
        for spans in self._spans.values():
            for _, _, label, _ in spans:
                counts[label] += 1
        return counts
