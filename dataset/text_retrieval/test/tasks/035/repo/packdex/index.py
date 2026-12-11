"""A compact in-memory inverted index whose posting lists are packed bytes."""

import math
import re
import struct
from collections import defaultdict
from typing import DefaultDict, Dict, Iterable, List, Mapping, Optional, Tuple

from packdex.weights import decode_tf, encode_tf, weighted_tf

# One posting: document id (uint32) and stored term frequency (uint16), little-endian.
_POSTING = struct.Struct("<IH")
# Serialized index: magic, number of documents, number of terms.
_HEADER = struct.Struct("<4sII")
# Before each term: byte length of the UTF-8 term, byte length of its postings.
_TERM_HEAD = struct.Struct("<HI")
_MAGIC = b"PDX1"
_NON_WORD = re.compile(r"[^0-9a-z]+")


def tokenize(text: str) -> List[str]:
    """Lower-case the text and split it on every run of characters that are not a-z or 0-9."""
    return [token for token in _NON_WORD.split(text.lower()) if token]


class PackedIndex:
    """Inverted index that keeps each posting list as one bytearray to save memory."""

    def __init__(self) -> None:
        self._postings: Dict[str, bytearray] = {}
        self._doc_count = 0

    def __len__(self) -> int:
        return self._doc_count

    def add_document(self, doc_id: int, fields: Mapping[str, str]) -> None:
        """Index a document given as {field name: text}; occurrences are boosted per field."""
        counts: DefaultDict[str, Dict[str, int]] = defaultdict(dict)
        for field, text in fields.items():
            for token in tokenize(text):
                counts[token][field] = counts[token].get(field, 0) + 1
        for term, per_field in counts.items():
            record = _POSTING.pack(doc_id, encode_tf(weighted_tf(per_field)))
            self._postings.setdefault(term, bytearray()).extend(record)
        self._doc_count += 1

    def doc_freq(self, term: str) -> int:
        """Number of indexed documents that contain the term."""
        return len(self._postings.get(term, b"")) // _POSTING.size

    def _idf(self, term: str) -> float:
        """Inverse document frequency log2(N / df); 0.0 for a term that is not indexed."""
        df = self.doc_freq(term)
        if df == 0:
            return 0.0
        return math.log2(self._doc_count / df)

    def score_query(self, terms: Iterable[str], limit: Optional[int] = None) -> List[Tuple[int, float]]:
        """
        Scores documents against a bag of query terms with TF-IDF. Each distinct query term contributes, for every document that contains it, the document's stored field-weighted frequency of the term multiplied by the term's inverse document frequency as the index defines it. A term repeated in the query counts once, terms that are not indexed are ignored, and query terms are matched exactly as given, without normalization. Every document that contains at least one query term is returned, even when its score is zero, sorted by score from highest to lowest and then by document id ascending. An empty or fully unknown query gives an empty list.

        Input-Output Arguments
        :param self: PackedIndex. An instance of the PackedIndex class that holds the packed posting lists and the document count.
        :param terms: Iterable[str]. The query terms.
        :param limit: Optional[int], optional. The maximum number of results to return; None returns all of them. Defaults to None.
        :return: List[Tuple[int, float]]. (document id, score) pairs, best first.
        """
        totals: DefaultDict[int, float] = defaultdict(float)
        for term in set(terms):
            blob = self._postings.get(term)
            if not blob:
                continue
            idf = self._idf(term)
            for doc_id, raw_tf in _POSTING.iter_unpack(blob):
                totals[doc_id] += decode_tf(raw_tf) * idf
        ranked = sorted(totals.items(), key=lambda item: (-item[1], item[0]))
        return ranked if limit is None else ranked[:limit]

    def to_bytes(self) -> bytes:
        """Serialize the index: a header, then each term's UTF-8 name followed by its posting bytes."""
        parts = [_HEADER.pack(_MAGIC, self._doc_count, len(self._postings))]
        for term in sorted(self._postings):
            name = term.encode("utf-8")
            blob = bytes(self._postings[term])
            parts.append(_TERM_HEAD.pack(len(name), len(blob)))
            parts.append(name)
            parts.append(blob)
        return b"".join(parts)

    @classmethod
    def from_bytes(cls, data: bytes) -> "PackedIndex":
        """Rebuild an index written by to_bytes; raises ValueError for data of another format."""
        magic, doc_count, term_count = _HEADER.unpack_from(data, 0)
        if magic != _MAGIC:
            raise ValueError("not a packdex index")
        index = cls()
        index._doc_count = doc_count
        offset = _HEADER.size
        for _ in range(term_count):
            name_len, blob_len = _TERM_HEAD.unpack_from(data, offset)
            offset += _TERM_HEAD.size
            term = data[offset:offset + name_len].decode("utf-8")
            offset += name_len
            index._postings[term] = bytearray(data[offset:offset + blob_len])
            offset += blob_len
        return index
