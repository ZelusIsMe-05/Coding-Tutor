"""Boolean and phrase retrieval over in-memory inverted indexes.

A postings map sends every index term to the ascending ids of the documents that
contain it; a positions map also records where in each document the term occurs.
Raw query terms are folded with the same analysis as the documents, so callers
can pass user input straight through.
"""

from functools import partial, reduce
from typing import Dict, Iterable, List, Mapping, Sequence, Set, Tuple

from rummage.analysis import fold_term, raw_tokens, tokenize

Postings = Dict[str, List[int]]
Positions = Dict[str, Dict[int, List[int]]]

QUERY_OR = "OR"
QUERY_NOT = "-"


def build_postings(documents: Mapping[int, str]) -> Postings:
    """Index the documents: every folded term maps to the ascending ids of the documents containing it."""
    found: Dict[str, Set[int]] = {}
    for doc_id, text in documents.items():
        for term in tokenize(text):
            found.setdefault(term, set()).add(doc_id)
    return {term: sorted(ids) for term, ids in sorted(found.items())}


def build_positions(documents: Mapping[int, str]) -> Positions:
    """Positional index: term -> document id -> token offsets. Discarded tokens still use up an offset."""
    positions: Positions = {}
    for doc_id, text in documents.items():
        for offset, token in enumerate(raw_tokens(text)):
            term = fold_term(token)
            if term:
                positions.setdefault(term, {}).setdefault(doc_id, []).append(offset)
    return positions


def postings_from_positions(positions: Positions) -> Postings:
    """Drop the offsets of a positional index, keeping only which documents hold each term."""
    return {term: sorted(by_doc) for term, by_doc in positions.items()}


def document_frequency(postings: Mapping[str, Sequence[int]], term: str) -> int:
    """How many documents contain the folded term; 0 for terms the analysis discards."""
    key = fold_term(term)
    return len(postings.get(key, ())) if key else 0


def all_documents(postings: Mapping[str, Sequence[int]]) -> List[int]:
    """Every document id that appears in at least one posting list, ascending."""
    return sorted(reduce(lambda acc, ids: acc.union(ids), postings.values(), set()))


def any_terms(postings: Mapping[str, Sequence[int]], terms: Iterable[str]) -> List[int]:
    """Disjunctive (OR) query: ids of the documents that contain at least one of the terms, ascending."""
    keys = {fold_term(term) for term in terms} - {""}
    hits = reduce(lambda acc, key: acc.union(postings.get(key, ())), keys, set())
    return sorted(hits)


def intersect_terms(postings: Mapping[str, Sequence[int]], terms: Iterable[str]) -> List[int]:
    """
    Answers a conjunctive (AND) query: returns the ids of the documents that contain every query term. Each raw term is folded exactly the way the documents were folded when the postings were built. Terms that fold to nothing are ignored rather than treated as unmatched, and a term repeated in the query (before or after folding) counts once. A remaining term that has no posting list, or an empty one, makes the result empty, and so does a query in which no term remains. The postings themselves are never modified.

    Input-Output Arguments
    :param postings: Mapping[str, Sequence[int]]. Index term -> ascending ids of the documents that contain it, as built by this module.
    :param terms: Iterable[str]. Raw query terms as typed by the user.
    :return: List[int]. Ids of the documents that match every term, in ascending order.
    """
    keys: List[str] = []
    for term in terms:
        key = fold_term(term)
        if key and key not in keys:
            keys.append(key)
    if not keys:
        return []
    lists = [postings.get(key) for key in keys]
    if not all(lists):
        return []
    lists.sort(key=len)
    common = reduce(lambda acc, ids: acc.intersection(ids), lists[1:], set(lists[0]))
    return sorted(common)


def exclude_terms(postings: Mapping[str, Sequence[int]], hits: Iterable[int], terms: Iterable[str]) -> List[int]:
    """Remove from hits every document that contains any of the terms, keeping the order of hits."""
    banned = set(any_terms(postings, terms))
    return [doc_id for doc_id in hits if doc_id not in banned]


def parse_boolean(query: str) -> Tuple[List[List[str]], List[str]]:
    """Split a query into OR-groups of AND-ed terms plus excluded terms.

    'red wine OR beer -cheap' -> ([['red', 'wine'], ['beer']], ['cheap']); exclusions apply to every group.
    """
    groups: List[List[str]] = [[]]
    excluded: List[str] = []
    for token in query.split():
        if token == QUERY_OR:
            if groups[-1]:
                groups.append([])
        elif token.startswith(QUERY_NOT) and len(token) > 1:
            excluded.append(token[1:])
        else:
            groups[-1].append(token)
    return [group for group in groups if group], excluded


def evaluate(postings: Mapping[str, Sequence[int]], query: str) -> List[int]:
    """Run a query written in the syntax of parse_boolean and return the matching ids, ascending."""
    groups, excluded = parse_boolean(query)
    hits = reduce(lambda acc, group: acc.union(intersect_terms(postings, group)), groups, set())
    return exclude_terms(postings, sorted(hits), excluded)


def phrase_hits(positions: Positions, phrase: str) -> List[int]:
    """Ids of the documents that contain the phrase's indexed terms at the same relative offsets.

    Discarded words inside the phrase keep their slot, so 'owner of the cafe' needs 'cafe' three tokens after 'owner'.
    """
    anchors = [(offset, fold_term(token)) for offset, token in enumerate(raw_tokens(phrase))]
    anchors = [(offset, term) for offset, term in anchors if term]
    if not anchors:
        return []
    first_offset, first_term = anchors[0]
    hits = []
    for doc_id, starts in sorted(positions.get(first_term, {}).items()):
        for start in starts:
            base = start - first_offset
            if all(base + offset in positions.get(term, {}).get(doc_id, ()) for offset, term in anchors[1:]):
                hits.append(doc_id)
                break
    return hits


def coverage(postings: Mapping[str, Sequence[int]], terms: Iterable[str], doc_id: int) -> float:
    """Share of the distinct folded query terms that the document contains (0.0 for an empty query)."""
    keys = {fold_term(term) for term in terms} - {""}
    if not keys:
        return 0.0
    present = sum(1 for key in keys if doc_id in postings.get(key, ()))
    return present / len(keys)


def most_selective(postings: Mapping[str, Sequence[int]], terms: Iterable[str], k: int = 3) -> List[Tuple[str, int]]:
    """The k query terms with the fewest matching documents, as (raw term, document frequency), rarest first."""
    frequency = partial(document_frequency, postings)
    scored = {term: frequency(term) for term in terms if fold_term(term)}
    return sorted(scored.items(), key=lambda item: (item[1], item[0]))[:k]


def summarize(postings: Mapping[str, Sequence[int]]) -> Dict[str, float]:
    """Basic statistics of an index: number of terms, number of documents and mean posting-list length."""
    lengths = [len(ids) for ids in postings.values()]
    return {
        "terms": float(len(lengths)),
        "documents": float(len(all_documents(postings))),
        "mean_postings": sum(lengths) / len(lengths) if lengths else 0.0,
    }
