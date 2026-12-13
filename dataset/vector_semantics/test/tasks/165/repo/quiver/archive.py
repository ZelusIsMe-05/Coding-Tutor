"""Writing, reading and querying quiver vector archives."""

import math
from typing import Dict, List, Mapping, Sequence, Tuple

from quiver.schema import pack_header, read_header, row_struct

Vector = List[float]


def vector_norm(vector: Sequence[float]) -> float:
    """Euclidean length of a vector."""
    return math.sqrt(sum(x * x for x in vector))


def encode_vectors(vectors: Mapping[str, Sequence[float]]) -> bytes:
    """
    Serialize word vectors into an archive, words sorted alphabetically.

    Every vector must have the same size, and words must be non-empty and free of newlines.
    """
    words = sorted(vectors)
    dims = {len(vectors[word]) for word in words}
    if len(dims) > 1:
        raise ValueError("all vectors must have the same dimension")
    for word in words:
        if not word or "\n" in word:
            raise ValueError(f"invalid word {word!r}")
    dim = dims.pop() if dims else 0
    vocab = "\n".join(words).encode("utf-8")
    row = row_struct(dim)
    parts = [pack_header(len(words), dim, len(vocab)), vocab]
    for word in words:
        vector = vectors[word]
        norm = vector_norm(vector)
        unit = [x / norm for x in vector] if norm else [0.0] * dim
        parts.append(row.pack(norm, *unit))
    return b"".join(parts)


def decode_vectors(blob: bytes, restore_norms: bool = True) -> Dict[str, Vector]:
    """
    Reads an archive written in the package's binary vector format back into word vectors. Words come back in the order in which the archive stores them, which is not necessarily alphabetical. Each stored row keeps the length of a vector apart from its unit-length direction: when restore_norms is true the original vectors are rebuilt by scaling the direction by the length, otherwise the unit-length directions are returned as stored. An archive that holds no word gives an empty dict. A blob that is not a valid archive raises ValueError.

    Input-Output Arguments
    :param blob: bytes. The raw content of the archive.
    :param restore_norms: bool, optional. Whether to rebuild the original vectors instead of returning unit vectors. Defaults to True.
    :return: Dict[str, List[float]]. Each stored word mapped to its vector, in archive order.
    """
    info = read_header(blob)
    start = info["body"]
    block = blob[start:start + info["vocab_bytes"]]
    words = block.decode("utf-8").split("\n") if info["words"] else []
    row = row_struct(info["dim"])
    rows_start = start + info["vocab_bytes"]
    vectors: Dict[str, List[float]] = {}
    for index, word in enumerate(words):
        norm, *unit = row.unpack_from(blob, rows_start + index * row.size)
        vectors[word] = [x * norm for x in unit] if restore_norms else list(unit)
    return vectors


def cosine(u: Sequence[float], v: Sequence[float]) -> float:
    """Cosine similarity of two vectors; 0.0 when either one is the zero vector."""
    nu, nv = vector_norm(u), vector_norm(v)
    if not nu or not nv:
        return 0.0
    return sum(a * b for a, b in zip(u, v)) / (nu * nv)


def rank_by_cosine(vectors: Mapping[str, Sequence[float]], query: str, k: int = 5) -> List[Tuple[str, float]]:
    """The k words most similar to query (query excluded), best first, ties broken alphabetically."""
    if query not in vectors:
        raise KeyError(query)
    target = vectors[query]
    scored = [(word, cosine(target, vec)) for word, vec in vectors.items() if word != query]
    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:k]


def archive_summary(blob: bytes) -> Tuple[int, int]:
    """(number of words, dimension) of an archive, read from its header only."""
    info = read_header(blob)
    return info["words"], info["dim"]
