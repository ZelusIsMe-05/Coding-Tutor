"""Association weighting and similarity for sparse distributional word vectors."""

import math
from typing import Dict, Iterable, List, Mapping, Set, Tuple

from sememe.cells import split_cell

Vector = Dict[str, float]


def vector_norm(vector: Mapping[str, float]) -> float:
    """Euclidean length of a sparse vector."""
    return math.sqrt(sum(value * value for value in vector.values()))


def cosine(u: Mapping[str, float], v: Mapping[str, float]) -> float:
    """Cosine similarity of two sparse vectors; 0.0 when either has no weight."""
    if len(u) > len(v):
        u, v = v, u
    dot = sum(weight * v[key] for key, weight in u.items() if key in v)
    denominator = vector_norm(u) * vector_norm(v)
    return dot / denominator if denominator else 0.0


def shared_contexts(u: Mapping[str, float], v: Mapping[str, float]) -> Set[str]:
    """Context words that carry a non-zero weight in both vectors."""
    return {key for key, weight in u.items() if weight and v.get(key)}


def ppmi_weights(counts: Mapping[str, int], alpha: float = 0.75, min_count: int = 1) -> Dict[str, Vector]:
    """
    Turns raw co-occurrence counts into sparse positive PMI vectors, one per target word. The counts map cells, packed the way the project packs them when it counts and stores co-occurrences, to the number of times a context word was seen near a target word. Cells counted fewer than min_count times are dropped before any total is computed. The context distribution is smoothed by raising each context word's total to the power alpha and renormalizing; target probabilities are not smoothed. PMI uses base-2 logarithms. Only strictly positive values are kept, and target words without any positive value are left out. An empty input, or one where every cell is dropped, gives an empty dict. Raises ValueError when alpha is outside the interval (0, 1] or min_count is below 1.

    Input-Output Arguments
    :param counts: Mapping[str, int]. Co-occurrence counts keyed by packed cells.
    :param alpha: float, optional. Exponent used to smooth the context distribution. Defaults to 0.75.
    :param min_count: int, optional. Smallest count a cell needs in order to be used. Defaults to 1.
    :return: Dict[str, Dict[str, float]]. For each target word, its context words mapped to their positive PMI weights.
    """
    if not 0 < alpha <= 1:
        raise ValueError(f"alpha must be in (0, 1], got {alpha}")
    if min_count < 1:
        raise ValueError(f"min_count must be at least 1, got {min_count}")
    cells = {split_cell(key): n for key, n in counts.items() if n >= min_count}
    if not cells:
        return {}
    total = sum(cells.values())
    target_totals = {target: 0 for _, target in cells}
    context_totals = {context: 0 for context, _ in cells}
    for (context, target), n in cells.items():
        target_totals[target] += n
        context_totals[context] += n
    smoothed = {context: n ** alpha for context, n in context_totals.items()}
    smoothed_total = sum(smoothed.values())
    vectors: Dict[str, Dict[str, float]] = {}
    for (context, target), n in cells.items():
        p_joint = n / total
        p_target = target_totals[target] / total
        p_context = smoothed[context] / smoothed_total
        pmi = math.log2(p_joint / (p_target * p_context))
        if pmi > 0:
            vectors.setdefault(target, {})[context] = pmi
    return vectors


def most_similar(vectors: Mapping[str, Vector], word: str, k: int = 5) -> List[Tuple[str, float]]:
    """Return the k words closest to `word` by cosine similarity, best first, ties alphabetical."""
    if word not in vectors:
        raise KeyError(word)
    if k < 1:
        raise ValueError("k must be positive")
    query = vectors[word]
    scored = [(other, cosine(query, vector)) for other, vector in vectors.items() if other != word]
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:k]


def keep_contexts(vectors: Mapping[str, Vector], allowed: Iterable[str]) -> Dict[str, Vector]:
    """Restrict every vector to the allowed context words, dropping vectors left empty."""
    allowed_set = set(allowed)
    pruned = {
        word: {context: weight for context, weight in vector.items() if context in allowed_set}
        for word, vector in vectors.items()
    }
    return {word: vector for word, vector in pruned.items() if vector}


def context_vocabulary(vectors: Mapping[str, Vector]) -> Set[str]:
    """Every context word that has a weight in at least one vector."""
    return {context for vector in vectors.values() for context in vector}
