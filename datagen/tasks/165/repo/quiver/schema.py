"""Binary layout of quiver vector archives.

An archive is a fixed-size header, then the vocabulary block (the UTF-8 words
joined by newlines), then one fixed-size row per word, in vocabulary order.
"""

import struct
from typing import Dict

MAGIC = b"QVR"
VERSION = 2

# magic, format version, word count, dimension, vocabulary block length in bytes
_HEADER = struct.Struct("<3sBIHI")


def pack_header(n_words: int, dim: int, vocab_bytes: int) -> bytes:
    """Pack the archive header for n_words vectors of size dim whose vocabulary block is vocab_bytes long."""
    return _HEADER.pack(MAGIC, VERSION, n_words, dim, vocab_bytes)


def read_header(blob: bytes) -> Dict[str, int]:
    """
    Parse the header at the start of an archive.

    Returns a dict with the keys "words" (number of stored vectors), "dim" (vector
    size), "vocab_bytes" (byte length of the vocabulary block) and "body" (byte
    offset where the vocabulary block starts). Raises ValueError when the blob is
    too short or its magic bytes or version do not match.
    """
    if len(blob) < _HEADER.size:
        raise ValueError("blob is too short to hold a quiver header")
    magic, version, words, dim, vocab_bytes = _HEADER.unpack_from(blob, 0)
    if magic != MAGIC:
        raise ValueError("not a quiver archive")
    if version != VERSION:
        raise ValueError(f"unsupported quiver format version {version}")
    return {"words": words, "dim": dim, "vocab_bytes": vocab_bytes, "body": _HEADER.size}


def row_struct(dim: int) -> struct.Struct:
    """
    Struct of one stored row for vectors of size dim.

    A row holds the vector's Euclidean norm as a little-endian float64 followed by
    its dim unit-length components as float32, so unpacking gives (norm, c1, ..., c_dim).
    """
    return struct.Struct(f"<d{dim}f")
