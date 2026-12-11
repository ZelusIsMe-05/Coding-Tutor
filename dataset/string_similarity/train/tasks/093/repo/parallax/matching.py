"""Fuzzy matching of a query against candidate strings, with memoized distances.

Memo keys and serialized memos use small fixed-size binary headers so that a
memo can be saved to disk and shared between runs.
"""

import struct
from typing import Iterable, List, Optional, Tuple

from parallax.distance import osa_distance
from parallax.memo import DistanceMemo

_LENGTH = struct.Struct("<H")
_DISTANCE = struct.Struct("<d")


def pair_key(a: str, b: str) -> bytes:
    """Pack an unordered pair of strings into one bytes key.

    The strings are sorted first, so pair_key(a, b) == pair_key(b, a); each is
    stored as a 2-byte little-endian length followed by its UTF-8 bytes.
    """
    packed = b""
    for text in sorted((a, b)):
        raw = text.encode("utf-8")
        packed += _LENGTH.pack(len(raw)) + raw
    return packed


def split_key(key: bytes) -> Tuple[str, str]:
    """Unpack a key made by pair_key back into its two strings, in sorted order."""
    texts: List[str] = []
    offset = 0
    for _ in range(2):
        (size,) = _LENGTH.unpack_from(key, offset)
        offset += _LENGTH.size
        texts.append(key[offset:offset + size].decode("utf-8"))
        offset += size
    return texts[0], texts[1]


def best_match(query: str, candidates: Iterable[str], memo: DistanceMemo,
               max_distance: float = 2.0) -> Optional[Tuple[str, float]]:
    """
    Finds the candidate closest to a query. Strings are compared case-insensitively with the project's transposition-aware edit distance, and every comparison goes through the given distance memo: the memo is consulted first, and a distance already stored there is trusted as is; when the memo has no entry for the pair, the distance is computed and stored, so the memo's hit and miss counters record exactly one lookup per candidate. Pairs are memoized without regard to order, so comparing a with b and later b with a share one entry. The candidate with the smallest distance wins, the earliest one on ties, and it is returned with its original spelling. If its distance exceeds max_distance, None is returned, but all candidates are still compared and memoized.

    Input-Output Arguments
    :param query: str. The possibly misspelled string to look up.
    :param candidates: Iterable[str]. The strings to compare with the query, in priority order.
    :param memo: DistanceMemo. The distance memo shared across calls.
    :param max_distance: float, optional. The largest distance accepted for a match. Defaults to 2.0.
    :return: Optional[Tuple[str, float]]. The best (candidate, distance) pair, or None when there is no candidate or none is close enough.
    """
    folded = query.casefold()
    best: Optional[Tuple[str, float]] = None
    for candidate in candidates:
        other = candidate.casefold()
        key = pair_key(folded, other)
        distance = memo.fetch(key)
        if distance is None:
            distance = osa_distance(folded, other)
            memo.keep(key, distance)
        if best is None or distance < best[1]:
            best = (candidate, distance)
    if best is None or best[1] > max_distance:
        return None
    return best


def dump_memo(memo: DistanceMemo) -> bytes:
    """Serialize a memo as length-prefixed keys, each followed by an 8-byte distance."""
    chunks = []
    for key, distance in memo.items():
        chunks.append(_LENGTH.pack(len(key)) + key + _DISTANCE.pack(distance))
    return b"".join(chunks)


def load_memo(blob: bytes, capacity: int = 4096) -> DistanceMemo:
    """Rebuild a memo from bytes written by dump_memo; its counters start at zero."""
    memo = DistanceMemo(capacity)
    offset = 0
    while offset < len(blob):
        (size,) = _LENGTH.unpack_from(blob, offset)
        offset += _LENGTH.size
        key = blob[offset:offset + size]
        offset += size
        (distance,) = _DISTANCE.unpack_from(blob, offset)
        offset += _DISTANCE.size
        memo.keep(key, distance)
    return memo
