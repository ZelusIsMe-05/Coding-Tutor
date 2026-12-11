"""Count-based word vectors: term cleaning, PPMI weighting and analogy lookup."""

import math
import string
from collections import Counter
from functools import lru_cache, reduce
from typing import Dict, Iterable, List, Mapping

Vector = Dict[str, float]

_CONTEXT_SMOOTHING = 0.75
_PLACEHOLDERS = frozenset({"<num>", "<unk>"})


@lru_cache(maxsize=None)
def clean_term(raw: str) -> str:
    """Lower-case a term and strip edge punctuation and a possessive 's.

    Terms made only of digits are replaced by the placeholder '<num>'.
    """
    term = raw.strip().lower().strip(string.punctuation)
    if term.endswith("'s"):
        term = term[:-2]
    return "<num>" if term.isdigit() else term


def ppmi_rows(counts: Mapping[str, Mapping[str, int]]) -> Dict[str, Vector]:
    """Weight raw counts with positive PMI and scale every row to unit length.

    Context counts are raised to the power 0.75 before they are turned into
    probabilities. Rows left without any positive cell are dropped.
    """
    context_totals: Counter = Counter()
    for row in counts.values():
        context_totals.update(row)
    smoothed = {ctx: n ** _CONTEXT_SMOOTHING for ctx, n in context_totals.items() if n > 0}
    smoothed_total = sum(smoothed.values())
    rows: Dict[str, Vector] = {}
    for word, row in counts.items():
        word_total = sum(row.values())
        pmi = {ctx: math.log(n * smoothed_total / (word_total * smoothed[ctx]))
               for ctx, n in row.items() if n > 0}
        cells = {ctx: w for ctx, w in pmi.items() if w > 0}
        norm = math.sqrt(sum(w * w for w in cells.values()))
        if norm:
            rows[word] = {ctx: w / norm for ctx, w in cells.items()}
    return rows


def rank_by_vector(space: Mapping[str, Vector], query: Mapping[str, float],
                   exclude: Iterable[str] = (), k: int = 3) -> List[str]:
    """Return the k words whose rows have the largest dot product with `query`.

    Scores equal to 9 decimals are ordered alphabetically. Excluded words and placeholder
    tokens such as '<num>' are never returned. Raises ValueError if k is below 1.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    skip = set(exclude) | _PLACEHOLDERS
    scored = []
    for word, row in space.items():
        if word not in skip:
            score = sum(weight * query.get(ctx, 0.0) for ctx, weight in row.items())
            scored.append((-round(score, 9), word))
    scored.sort()
    return [word for _, word in scored[:k]]


def solve_analogy(counts: Mapping[str, Mapping[str, int]], a: str, b: str, c: str,
                  top_n: int = 3) -> List[str]:
    """
    Answers the analogy "a is to b as c is to ?" from raw co-occurrence counts. The counts are weighted exactly the way the project weights every vector space, and the three query words are cleaned with the project's term rules before they are looked up. Candidates are ranked by cosine similarity to the vector of b minus the vector of a plus the vector of c (each vector taken as stored in the weighted space), best first, with ties broken alphabetically. The three query words and the project's placeholder tokens are never proposed. A query word that has no vector after cleaning raises KeyError with its cleaned form, and a top_n below 1 raises ValueError.

    Input-Output Arguments
    :param counts: Mapping[str, Mapping[str, int]]. Raw co-occurrence counts, keyed by target term and then by context term.
    :param a: str. First word of the known pair, as typed by the user.
    :param b: str. Second word of the known pair, as typed by the user.
    :param c: str. Word whose counterpart is wanted, as typed by the user.
    :param top_n: int, optional. Maximum number of answers. Defaults to 3.
    :return: List[str]. Up to top_n cleaned candidate words, best first.
    """
    space = ppmi_rows(counts)
    terms = [clean_term(word) for word in (a, b, c)]
    for term in terms:
        if term not in space:
            raise KeyError(term)
    signed_rows = zip((-1.0, 1.0, 1.0), (space[term] for term in terms))

    def accumulate(offset: Counter, item) -> Counter:
        sign, row = item
        for ctx, weight in row.items():
            offset[ctx] += sign * weight
        return offset

    offset = reduce(accumulate, signed_rows, Counter())
    return rank_by_vector(space, offset, exclude=terms, k=top_n)


def most_similar(counts: Mapping[str, Mapping[str, int]], word: str, k: int = 3) -> List[str]:
    """Nearest neighbours of a word by cosine similarity in the PPMI space."""
    space = ppmi_rows(counts)
    term = clean_term(word)
    return rank_by_vector(space, space[term], exclude={term}, k=k)
