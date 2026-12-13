"""One-to-one linkage of two lists of short records by trigram similarity."""

import itertools
from typing import Dict, List, Optional, Sequence, Tuple

from joinery.scoring import fold, trigram_dice

# Pairs scoring below this are treated as different entities.
MIN_SIMILARITY = 0.62

Pair = Tuple[int, int, float]


def exact_pairs(left: Sequence[str], right: Sequence[str]) -> List[Tuple[int, int]]:
    """Index pairs whose folded strings are identical, using each index at most once."""
    first_right: Dict[str, int] = {}
    for j, text in enumerate(right):
        first_right.setdefault(fold(text), j)
    pairs, used = [], set()
    for i, text in enumerate(left):
        j = first_right.get(fold(text))
        if j is not None and j not in used:
            used.add(j)
            pairs.append((i, j))
    return pairs


def pair_up(left: Sequence[str], right: Sequence[str], min_score: Optional[float] = None) -> List[Pair]:
    """
    Links records of two lists that probably name the same entity. Every left record is compared with every right record using the project's standard string similarity, and only pairs whose similarity reaches the threshold are considered; by default the threshold is the project's linkage threshold. Linking is one-to-one and greedy: the highest-scoring pair is linked first, ties go to the smaller left index and then the smaller right index, and a pair is skipped when either of its records is already linked. Scores are rounded to three decimals. If either list is empty the result is empty.

    Input-Output Arguments
    :param left: Sequence[str]. The records of the first list.
    :param right: Sequence[str]. The records of the second list.
    :param min_score: Optional[float], optional. A threshold that overrides the project's linkage threshold. It must be greater than 0 and at most 1, otherwise ValueError is raised. Defaults to None.
    :return: List[Tuple[int, int, float]]. One (left index, right index, score) triple per link, sorted by left index.
    """
    threshold = MIN_SIMILARITY if min_score is None else min_score
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"min_score must be in (0, 1], got {threshold}")
    candidates = []
    for (i, a), (j, b) in itertools.product(enumerate(left), enumerate(right)):
        score = trigram_dice(a, b)
        if score >= threshold:
            candidates.append((-score, i, j))
    candidates.sort()
    linked_left, linked_right = set(), set()
    links = []
    for neg_score, i, j in candidates:
        if i in linked_left or j in linked_right:
            continue
        linked_left.add(i)
        linked_right.add(j)
        links.append((i, j, round(-neg_score, 3)))
    links.sort()
    return links


def unpaired(left: Sequence[str], right: Sequence[str], links: Sequence[Pair]) -> Tuple[List[int], List[int]]:
    """Indices on each side that take part in no link."""
    linked_left = {i for i, _, _ in links}
    linked_right = {j for _, j, _ in links}
    return ([i for i in range(len(left)) if i not in linked_left],
            [j for j in range(len(right)) if j not in linked_right])
