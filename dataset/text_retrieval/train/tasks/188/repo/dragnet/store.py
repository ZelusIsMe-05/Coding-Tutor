"""Append-only positional inverted index with cached phrase lookups."""

from functools import lru_cache, partial, reduce
from typing import Dict, Iterable, List, Tuple

from dragnet.analysis import term_positions
from dragnet.errors import DuplicateDocument

AnalyzedPhrase = Tuple[Tuple[str, int], ...]


class PositionalIndex:
    """Maps every term to the documents and positions where it occurs."""

    def __init__(self) -> None:
        # term -> {doc_id: [positions in increasing order]}
        self.postings: Dict[str, Dict[str, List[int]]] = {}
        # doc_id -> number of indexed terms; also the registry of known documents
        self.lengths: Dict[str, int] = {}

    def __len__(self) -> int:
        return len(self.lengths)

    @property
    def version(self) -> int:
        """Documents are never removed, so the document count doubles as the index version."""
        return len(self.lengths)

    def document_frequency(self, term: str) -> int:
        """Number of documents that contain the (already analyzed) term."""
        return len(self.postings.get(term, {}))

    def positions(self, term: str, doc_id: str) -> List[int]:
        """Positions of an analyzed term in one document; empty if it does not occur there."""
        return list(self.postings.get(term, {}).get(doc_id, []))

    def phrase_search(self, phrase: str) -> List[str]:
        """Ids of the documents that contain the phrase, sorted; results are cached per version."""
        return list(_phrase_docs(self, self.version, tuple(term_positions(phrase))))


@lru_cache(maxsize=512)
def _phrase_docs(index: PositionalIndex, version: int, phrase: AnalyzedPhrase) -> Tuple[str, ...]:
    """Find documents holding every phrase term at the phrase's relative offsets."""
    if not phrase:
        return ()
    lists = [index.postings.get(term, {}) for term, _ in phrase]
    candidates = reduce(lambda found, docs: found & docs.keys(), lists[1:], set(lists[0]))
    base = phrase[0][1]
    hits = []
    for doc_id in sorted(candidates):
        for start in lists[0][doc_id]:
            if all(start + offset - base in lists[i][doc_id] for i, (_, offset) in enumerate(phrase)):
                hits.append(doc_id)
                break
    return tuple(hits)


def ingest(index: PositionalIndex, doc_id: str, text: str) -> int:
    """
    Adds one document to a positional index. The text is analyzed exactly like queries are, and every indexed term is recorded with the document id and the position where it occurs, so that later phrase searches can match it; words that are not indexed still count when positions are assigned. The document is registered in the index even when none of its words is indexable, and it shows up in phrase searches made after the call, including searches that were already answered before. Adding an id that the index already holds raises the project's duplicate-document error and leaves the index unchanged.

    Input-Output Arguments
    :param index: PositionalIndex. The index to extend in place.
    :param doc_id: str. The identifier of the new document.
    :param text: str. The raw text of the document.
    :return: int. The number of indexed terms in the document, counting repeats.
    """
    if doc_id in index.lengths:
        raise DuplicateDocument(doc_id)
    pairs = term_positions(text)
    for term, position in pairs:
        docs = index.postings.setdefault(term, {})
        docs.setdefault(doc_id, []).append(position)
    index.lengths[doc_id] = len(pairs)
    return len(pairs)


def ingest_many(index: PositionalIndex, documents: Iterable[Tuple[str, str]]) -> int:
    """Ingest (doc_id, text) pairs in order and return the total number of indexed terms."""
    add = partial(ingest, index)
    return sum(add(doc_id, text) for doc_id, text in documents)


def vocabulary(index: PositionalIndex) -> List[str]:
    """All indexed terms in alphabetical order."""
    return sorted(index.postings)
