"""Field-aware inverted index construction."""

from collections import Counter
from typing import Dict, Mapping

from querent.analysis import tokenize

FIELD_SEPARATOR = ":"


def index_key(field: str, term: str) -> str:
    """Posting-list key of an analyzed term inside a field, e.g. 'title:cat'."""
    return f"{field}{FIELD_SEPARATOR}{term}"


def build_index(docs: Mapping[str, Mapping[str, str]]) -> Dict[str, Dict[str, int]]:
    """Index documents given as {doc_id: {field: text}}.

    Keys are 'field:term' strings (see index_key) and each value maps a doc id to
    the frequency of the term in that field.
    """
    index: Dict[str, Dict[str, int]] = {}
    for doc_id, fields in docs.items():
        for field, text in fields.items():
            for term, tf in Counter(tokenize(text)).items():
                index.setdefault(index_key(field, term), {})[doc_id] = tf
    return index
