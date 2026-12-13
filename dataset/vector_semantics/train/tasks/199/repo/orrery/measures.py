"""Weighting and similarity measures for sparse distributional vectors.

A vector maps context features (neighbouring words, dependency relations, ...)
to weights. Only positive weights carry information in this package.
"""

import math
from collections import Counter
from typing import Dict, Mapping

Vector = Mapping[str, float]


def ppmi_vectors(counts: Mapping[str, Mapping[str, int]]) -> Dict[str, Dict[str, float]]:
    """Turn word-by-context co-occurrence counts into positive PMI vectors, dropping non-positive cells."""
    word_totals = {word: sum(row.values()) for word, row in counts.items()}
    context_totals: Counter = Counter()
    for row in counts.values():
        context_totals.update(row)
    grand = sum(word_totals.values())
    vectors: Dict[str, Dict[str, float]] = {}
    for word, row in counts.items():
        vector = {}
        for context, n in row.items():
            if n <= 0:
                continue
            pmi = math.log(n * grand / (word_totals[word] * context_totals[context]))
            if pmi > 0:
                vector[context] = pmi
        vectors[word] = vector
    return vectors


def cosine(u: Vector, v: Vector) -> float:
    """Cosine of the angle between two sparse vectors; 0.0 if either has zero length."""
    dot = sum(w * v.get(f, 0.0) for f, w in u.items())
    norm = math.sqrt(sum(w * w for w in u.values())) * math.sqrt(sum(w * w for w in v.values()))
    return dot / norm if norm else 0.0


def lin_similarity(u: Vector, v: Vector) -> float:
    """Lin's (1998) similarity: the positive weight both vectors put on their shared features,
    divided by the total positive weight of the two vectors (0.0 when both are empty)."""
    pos_u = {f: w for f, w in u.items() if w > 0}
    pos_v = {f: w for f, w in v.items() if w > 0}
    total = sum(pos_u.values()) + sum(pos_v.values())
    if total == 0:
        return 0.0
    shared = sum(pos_u[f] + pos_v[f] for f in sorted(pos_u.keys() & pos_v.keys()))
    return shared / total
