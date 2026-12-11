"""Character-offset entity annotations over a small collection of documents.

Spans are (start, end, label) tuples with Python slice semantics on the document text.
Labels are always stored in normalized form, see normalize_label.
"""

import json
import re
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Tuple, Union

SpanTuple = Tuple[int, int, str]
PathLike = Union[str, Path]

# Long or tool-specific label names mapped onto the project's short tag set.
_LABEL_ALIASES: Dict[str, str] = {
    "PERSON": "PER",
    "PERS": "PER",
    "ORGANIZATION": "ORG",
    "ORGANISATION": "ORG",
    "LOCATION": "LOC",
    "GPE": "LOC",
    "MISCELLANEOUS": "MISC",
}
_BIO_PREFIX = re.compile(r"^[BI]-")
_SEPARATORS = re.compile(r"[\s\-]+")


def normalize_label(raw: str) -> str:
    """Canonical label: trimmed and upper-cased, a leading 'B-'/'I-' tag prefix removed, runs of
    spaces or hyphens turned into '_', then aliases mapped (PERSON -> PER, GPE -> LOC, ...)."""
    label = _BIO_PREFIX.sub("", raw.strip().upper())
    label = _SEPARATORS.sub("_", label).strip("_")
    return _LABEL_ALIASES.get(label, label)


class AnnotatedCorpus:
    """Documents with character-offset entity spans, keyed by document id."""

    def __init__(self, name: str = "corpus") -> None:
        self.name = name
        self._texts: Dict[str, str] = {}
        self._spans: Dict[str, List[SpanTuple]] = {}

    def __len__(self) -> int:
        return len(self._texts)

    def __contains__(self, doc_id: object) -> bool:
        return doc_id in self._texts

    def doc_ids(self) -> List[str]:
        """Document ids in insertion order."""
        return list(self._texts)

    def add_document(self, doc_id: str, text: str, spans: Iterable[SpanTuple] = ()) -> None:
        """Register a document with its initial spans, validated and normalized like any edit.
        A duplicate id or an invalid span raises ValueError and leaves the corpus unchanged."""
        if doc_id in self._texts:
            raise ValueError(f"duplicate document id {doc_id!r}")
        self._texts[doc_id] = text
        self._spans[doc_id] = []
        try:
            with self.amend(doc_id) as draft:
                draft.extend(spans)
        except ValueError:
            del self._texts[doc_id]
            del self._spans[doc_id]
            raise

    def text(self, doc_id: str) -> str:
        """Raw text of a document."""
        return self._texts[doc_id]

    def spans(self, doc_id: str) -> List[SpanTuple]:
        """Copy of a document's spans in (start, end, label) order."""
        return list(self._spans[doc_id])

    def covered_text(self, doc_id: str) -> List[Tuple[str, str]]:
        """(surface string, label) for every span of a document."""
        text = self._texts[doc_id]
        return [(text[start:end], label) for start, end, label in self._spans[doc_id]]

    def label_counts(self) -> Counter:
        """How many spans carry each label across the whole corpus."""
        return Counter(label for spans in self._spans.values() for _, _, label in spans)

    def overlapping_pairs(self, doc_id: str) -> List[Tuple[SpanTuple, SpanTuple]]:
        """Pairs of spans of one document that share at least one character."""
        spans = self._spans[doc_id]
        pairs = []
        for i, first in enumerate(spans):
            for second in spans[i + 1:]:
                if second[0] >= first[1]:
                    break
                pairs.append((first, second))
        return pairs

    @contextmanager
    def amend(self, doc_id: str) -> Iterator[List[Tuple[int, int, str]]]:
        """
        Opens an editing session on the spans of one document, for use in a with statement. The session yields a draft list holding a copy of the document's current spans as (start, end, label) tuples, which the caller may change freely; the stored spans do not change while the block runs. When the block ends normally, every draft span is cleaned and checked: its label is normalized the way the corpus normalizes labels everywhere, its offsets must satisfy 0 <= start < end <= the length of the document text, and its normalized label must not be empty, otherwise ValueError is raised. Spans that are equal after cleaning are merged, and the result replaces the document's spans, sorted by (start, end, label). If the block raises, or a span is invalid, the stored spans stay exactly as they were and the exception propagates. An unknown document id raises KeyError when the session is opened.

        Input-Output Arguments
        :param self: AnnotatedCorpus. The corpus that holds the document texts and their spans.
        :param doc_id: str. The id of the document to edit.
        :return: Iterator[List[Tuple[int, int, str]]]. Yields the draft list of spans once; nothing is returned.
        """
        text = self._texts[doc_id]
        draft = list(self._spans[doc_id])
        yield draft
        cleaned = set()
        for start, end, label in draft:
            label = normalize_label(label)
            if not 0 <= start < end <= len(text) or not label:
                raise ValueError(f"invalid span ({start}, {end}, {label!r}) in document {doc_id!r}")
            cleaned.add((start, end, label))
        self._spans[doc_id] = sorted(cleaned)

    def relabel(self, old: str, new: str) -> int:
        """Rename a label in every document; returns how many spans were renamed."""
        source, target = normalize_label(old), normalize_label(new)
        renamed = 0
        for doc_id in self._texts:
            with self.amend(doc_id) as draft:
                for i, (start, end, label) in enumerate(draft):
                    if label == source:
                        draft[i] = (start, end, target)
                        renamed += 1
        return renamed

    def to_records(self) -> List[dict]:
        """JSON-ready records, one {"id", "text", "spans"} dict per document."""
        return [{"id": doc_id, "text": text, "spans": [list(span) for span in self._spans[doc_id]]}
                for doc_id, text in self._texts.items()]

    def save_jsonl(self, path: PathLike) -> None:
        """Write one JSON record per line, UTF-8 encoded."""
        with open(path, "w", encoding="utf-8") as handle:
            for record in self.to_records():
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    @classmethod
    def load_jsonl(cls, path: PathLike, name: str = "corpus") -> "AnnotatedCorpus":
        """Read a file written by save_jsonl; blank lines are skipped."""
        corpus = cls(name)
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    record = json.loads(line)
                    corpus.add_document(record["id"], record["text"],
                                        [tuple(span) for span in record["spans"]])
        return corpus


def exact_match_f1(gold: AnnotatedCorpus, predicted: AnnotatedCorpus) -> float:
    """Micro-averaged F1 of exact (start, end, label) matches over the documents both corpora share."""
    true_pos = false_pos = false_neg = 0
    for doc_id in gold.doc_ids():
        if doc_id not in predicted:
            continue
        expected, found = set(gold.spans(doc_id)), set(predicted.spans(doc_id))
        true_pos += len(expected & found)
        false_pos += len(found - expected)
        false_neg += len(expected - found)
    if true_pos == 0:
        return 0.0
    precision = true_pos / (true_pos + false_pos)
    recall = true_pos / (true_pos + false_neg)
    return 2 * precision * recall / (precision + recall)
