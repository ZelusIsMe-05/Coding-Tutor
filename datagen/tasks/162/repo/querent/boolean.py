"""Boolean must / should / must_not matching over the field-qualified index."""

from typing import Dict, List, Mapping, Sequence, Set, Tuple

from querent.analysis import analyze_term
from querent.index import FIELD_SEPARATOR
from querent.validation import check_clauses


def docs_for(index: Mapping[str, Mapping[str, int]], term: str) -> Set[str]:
    """Ids of the documents that contain an already analyzed term in any field."""
    return {
        doc_id
        for key, postings in index.items()
        if key.partition(FIELD_SEPARATOR)[2] == term
        for doc_id, tf in postings.items()
        if tf > 0
    }


def boolean_match(
    index: Mapping[str, Mapping[str, int]],
    query: Mapping[str, Sequence[str]],
) -> List[Tuple[str, int]]:
    """
    Evaluates a structured boolean query against the index and ranks the matching documents. The query maps clause names to lists of terms: a match must contain every `must` term and none of the `must_not` terms, and when there is no `must` term it must contain at least one `should` term. Query terms are analyzed exactly like indexed text, and a term matches a document when it occurs in any of the document's fields. The query is first checked by the project's query validation, so a malformed query raises the same error, carrying the same code, as every other query entry point. Each match is scored by the number of distinct analyzed `should` terms it contains. Results are sorted by score, highest first, then by document id; a query that matches nothing returns an empty list.

    Input-Output Arguments
    :param index: Mapping[str, Mapping[str, int]]. The inverted index built by the project's indexer.
    :param query: Mapping[str, Sequence[str]]. Clause name ('must', 'should' or 'must_not') to the raw terms of that clause; missing clauses are empty.
    :return: List[Tuple[str, int]]. (document id, score) pairs of the matching documents, best first.
    """
    check_clauses(query)
    clauses = {
        name: {analyze_term(term) for term in query.get(name, ())}
        for name in ("must", "should", "must_not")
    }
    hits = {term: docs_for(index, term) for terms in clauses.values() for term in terms}
    if clauses["must"]:
        candidates = set.intersection(*(hits[term] for term in clauses["must"]))
    else:
        candidates = set().union(*(hits[term] for term in clauses["should"]))
    for term in clauses["must_not"]:
        candidates -= hits[term]
    scores = {
        doc_id: sum(doc_id in hits[term] for term in clauses["should"])
        for doc_id in candidates
    }
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def explain_match(index: Mapping[str, Mapping[str, int]], doc_id: str,
                  terms: Sequence[str]) -> Dict[str, List[str]]:
    """Map each analyzed term to the sorted fields of `doc_id` that contain it."""
    wanted = {analyze_term(term) for term in terms}
    fields: Dict[str, List[str]] = {term: [] for term in sorted(wanted) if term}
    for key, postings in index.items():
        field, _, term = key.partition(FIELD_SEPARATOR)
        if term in fields and postings.get(doc_id, 0) > 0:
            fields[term].append(field)
    return {term: sorted(found) for term, found in fields.items()}
