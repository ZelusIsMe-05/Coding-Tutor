"""Compact binary serialization of n-gram models.

Layout, with every integer little-endian:
    header   magic, order, smoothing code, vocabulary size, number of entries
    vocab    each word as a one-byte length followed by its UTF-8 bytes
    entries  each n-gram as `order` uint16 word ids followed by a uint32 count
"""

import struct
from typing import Dict, List, Tuple

from gramvault.errors import ModelFormatError
from gramvault.model import NgramModel
from gramvault.smoothing import code_for, smoother_for

MAGIC = b"GVM2"
HEADER = struct.Struct("<4sBBHI")
_WORD_LENGTH = struct.Struct("<B")


def _entry_struct(order: int) -> struct.Struct:
    """Struct for one n-gram entry: `order` uint16 word ids, then a uint32 count."""
    return struct.Struct(f"<{order}HI")


def pack_model(model: NgramModel) -> bytes:
    """Serialize a model; entries are written in sorted n-gram order so output is reproducible."""
    index = {word: i for i, word in enumerate(model.vocab)}
    parts = [HEADER.pack(MAGIC, model.order, code_for(model.smoother),
                         len(model.vocab), len(model.counts))]
    for word in model.vocab:
        raw = word.encode("utf-8")
        if len(raw) > 0xFF:
            raise ValueError(f"word too long to serialize: {word[:20]!r}")
        parts.append(_WORD_LENGTH.pack(len(raw)) + raw)
    entry = _entry_struct(model.order)
    for ngram in sorted(model.counts):
        parts.append(entry.pack(*(index[word] for word in ngram), model.counts[ngram]))
    return b"".join(parts)


def read_body(blob: bytes, offset: int, vocab_size: int, order: int,
              n_entries: int) -> Tuple[List[str], Dict[Tuple[str, ...], int], int]:
    """Decode the vocabulary and n-gram table that start at `offset`.

    Returns (vocabulary, counts keyed by word tuples, offset just past the last entry).
    Truncated data, bad UTF-8 or unknown word ids raise ModelFormatError.
    """
    vocab: List[str] = []
    counts: Dict[Tuple[str, ...], int] = {}
    try:
        for _ in range(vocab_size):
            (length,) = _WORD_LENGTH.unpack_from(blob, offset)
            offset += _WORD_LENGTH.size
            raw = blob[offset:offset + length]
            if len(raw) != length:
                raise ModelFormatError("the vocabulary is truncated")
            vocab.append(raw.decode("utf-8"))
            offset += length
        entry = _entry_struct(order)
        for _ in range(n_entries):
            *ids, count = entry.unpack_from(blob, offset)
            offset += entry.size
            counts[tuple(vocab[i] for i in ids)] = count
    except struct.error as exc:
        raise ModelFormatError(f"the model body is truncated: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ModelFormatError("a vocabulary entry is not valid UTF-8") from exc
    except IndexError as exc:
        raise ModelFormatError("an entry refers to an unknown word id") from exc
    return vocab, counts, offset


def unpack_model(blob: bytes) -> NgramModel:
    """
    Rebuilds an n-gram model from the bytes written by the module's serializer. The fixed-size header is checked first: data too short to hold it, or not starting with the format's magic marker, is rejected. The smoothing code stored in the header is turned into a fresh smoother through the project's smoother registry, and a code that nobody registered is rejected. The vocabulary and n-gram table that follow the header are then decoded, and any bytes left over after the table make the blob invalid. Every rejection raises the package's model-format error.

    Input-Output Arguments
    :param blob: bytes. A serialized model.
    :return: NgramModel. The decoded model, with the same order, vocabulary, counts and smoothing scheme as the model that was serialized.
    """
    if len(blob) < HEADER.size:
        raise ModelFormatError(f"need at least {HEADER.size} bytes, got {len(blob)}")
    magic, order, code, vocab_size, n_entries = HEADER.unpack_from(blob)
    if magic != MAGIC:
        raise ModelFormatError(f"not a gramvault model (magic {magic!r})")
    try:
        smoother = smoother_for(code)
    except KeyError as exc:
        raise ModelFormatError(f"unknown smoothing code {code}") from exc
    vocab, counts, end = read_body(blob, HEADER.size, vocab_size, order, n_entries)
    if end != len(blob):
        raise ModelFormatError(f"{len(blob) - end} unexpected bytes after the n-gram table")
    return NgramModel(order, vocab, counts, smoother)


def describe(blob: bytes) -> Dict[str, int]:
    """Header fields of a serialized model, for listing models without loading them."""
    if len(blob) < HEADER.size:
        raise ModelFormatError("blob is shorter than the header")
    _, order, code, vocab_size, n_entries = HEADER.unpack_from(blob)
    return {"order": order, "smoothing": code, "vocabulary": vocab_size, "entries": n_entries}
