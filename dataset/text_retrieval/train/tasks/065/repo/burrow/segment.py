"""Immutable index segments whose postings are packed into compact binary blocks."""

import struct
from typing import Dict, Iterable, Iterator, List, Mapping, Tuple

from burrow.validation import SegmentError, validate_doc_id, validate_term

Posting = Tuple[int, int]


class Segment:
    """A read-only inverted index segment.

    Each normalized term owns one packed block of postings sorted by document id. Inside a
    block, every record stores the gap to the previous document id and the term frequency.
    """

    MAGIC = b"BRW1"
    MAX_TF = 0xFFFF
    _HEADER = struct.Struct("<4sI")    # magic, number of terms
    _TERM_HEAD = struct.Struct("<BI")  # term byte length, block byte length
    _RECORD = struct.Struct("<IH")     # doc-id gap, term frequency

    def __init__(self, blocks: Mapping[str, bytes]) -> None:
        self._blocks: Dict[str, bytes] = dict(blocks)

    @classmethod
    def from_postings(cls, index: Mapping[str, Mapping[int, int]]) -> "Segment":
        """Pack an in-memory {term: {doc_id: tf}} index; terms are validated and normalized.

        Terms that normalize to the same key are merged and their frequencies added,
        saturating at MAX_TF.
        """
        merged: Dict[str, Dict[int, int]] = {}
        for term, docs in index.items():
            bucket = merged.setdefault(validate_term(term), {})
            for doc_id, tf in docs.items():
                validate_doc_id(doc_id)
                if tf <= 0:
                    raise ValueError(f"term frequency must be positive, got {tf}")
                bucket[doc_id] = min(bucket.get(doc_id, 0) + tf, cls.MAX_TF)
        blocks = {}
        for key, docs in merged.items():
            previous = 0
            records = []
            for doc_id in sorted(docs):
                records.append(cls._RECORD.pack(doc_id - previous, docs[doc_id]))
                previous = doc_id
            blocks[key] = b"".join(records)
        return cls(blocks)

    def to_bytes(self) -> bytes:
        """Serialize the segment: a header, then every term in sorted order with its block."""
        parts = [self._HEADER.pack(self.MAGIC, len(self._blocks))]
        for term in sorted(self._blocks):
            raw = term.encode("utf-8")
            block = self._blocks[term]
            parts.append(self._TERM_HEAD.pack(len(raw), len(block)))
            parts.append(raw)
            parts.append(block)
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, data: bytes) -> "Segment":
        """Rebuild a segment written by to_bytes; raises SegmentError on malformed input."""
        if len(data) < cls._HEADER.size:
            raise SegmentError("S003", "truncated header")
        magic, count = cls._HEADER.unpack_from(data, 0)
        if magic != cls.MAGIC:
            raise SegmentError("S001", "not a burrow segment")
        offset = cls._HEADER.size
        blocks = {}
        for _ in range(count):
            if offset + cls._TERM_HEAD.size > len(data):
                raise SegmentError("S003", "truncated term header")
            term_len, block_len = cls._TERM_HEAD.unpack_from(data, offset)
            offset += cls._TERM_HEAD.size
            end = offset + term_len + block_len
            if end > len(data) or block_len % cls._RECORD.size:
                raise SegmentError("S003", "truncated postings block")
            term = data[offset:offset + term_len].decode("utf-8")
            blocks[term] = bytes(data[offset + term_len:end])
            offset = end
        if offset != len(data):
            raise SegmentError("S002", "trailing bytes after the last term")
        return cls(blocks)

    def __len__(self) -> int:
        return len(self._blocks)

    def terms(self) -> List[str]:
        """The normalized terms of the segment, sorted."""
        return sorted(self._blocks)

    def document_frequency(self, term: str) -> int:
        """Number of documents that contain `term` (0 if the segment lacks it)."""
        return len(self._blocks.get(validate_term(term), b"")) // self._RECORD.size

    def postings(self, term: str) -> List[Posting]:
        """
        Decodes the postings of a term from its packed block. The term is checked and normalized by the same validation the segment applies when it is written, so an invalid term raises that validation's error, carrying its code, instead of being looked up. A term that the segment does not contain has no postings.

        Input-Output Arguments
        :param self: Segment. The segment that holds one packed block of postings per normalized term.
        :param term: str. The term to look up, in any letter case.
        :return: List[Tuple[int, int]]. The (document id, term frequency) pairs of the term, with absolute document ids in ascending order; empty if the term is absent.
        """
        key = validate_term(term)
        block = self._blocks.get(key)
        if block is None:
            return []
        result = []
        doc_id = 0
        for gap, tf in self._RECORD.iter_unpack(block):
            doc_id += gap
            result.append((doc_id, tf))
        return result

    def total_frequency(self, term: str) -> int:
        """Sum of the term's frequencies over all documents."""
        return sum(tf for _, tf in self.postings(term))

    def iter_postings_lists(self) -> Iterator[Tuple[str, List[Posting]]]:
        """Yield (term, postings) for every term, in sorted term order."""
        for term in self.terms():
            yield term, self.postings(term)

    def conjunctive(self, terms: Iterable[str]) -> List[int]:
        """Ids of the documents that contain every one of the terms, ascending."""
        result = None
        for term in terms:
            ids = {doc_id for doc_id, _ in self.postings(term)}
            result = ids if result is None else result & ids
        return sorted(result or ())
