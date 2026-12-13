"""Similarity measures over sparse vectors stored as {context: weight} dicts."""

import math
from typing import Mapping

SparseVector = Mapping[str, float]


def norm(vector: SparseVector) -> float:
    """Euclidean length of a sparse vector."""
    return math.sqrt(sum(weight * weight for weight in vector.values()))


def dot(u: SparseVector, v: SparseVector) -> float:
    """Dot product of two sparse vectors, iterating over the shorter one."""
    if len(u) > len(v):
        u, v = v, u
    return sum(weight * v.get(context, 0.0) for context, weight in u.items())


def cosine(u: SparseVector, v: SparseVector) -> float:
    """Cosine similarity of two sparse vectors.

    PPMI rows of rare words are often empty, so a vector without any non-zero weight
    has similarity 0.0 with everything instead of raising ZeroDivisionError.
    """
    nu, nv = norm(u), norm(v)
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return dot(u, v) / (nu * nv)


def weighted_jaccard(u: SparseVector, v: SparseVector) -> float:
    """Sum of element-wise minima over sum of maxima; 0.0 for two empty vectors."""
    keys = set(u) | set(v)
    top = sum(max(u.get(k, 0.0), v.get(k, 0.0)) for k in keys)
    if top == 0.0:
        return 0.0
    return sum(min(u.get(k, 0.0), v.get(k, 0.0)) for k in keys) / top
