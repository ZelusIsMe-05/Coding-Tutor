"""Reproducible split assignment based on stable text digests."""

import hashlib

_BUCKET_SPAN = 16 ** 8


def split_key(text: str) -> str:
    """Stable ordering key for splitting: the SHA-1 hex digest of the case-folded, whitespace-collapsed text.

    It never depends on insertion order or on Python's hash seed, so splits are reproducible.
    """
    canonical = " ".join(text.casefold().split())
    return hashlib.sha1(canonical.encode("utf-8")).hexdigest()


def bucket(text: str, buckets: int) -> int:
    """Assign a text to one of `buckets` folds using the first 8 hex digits of its split key."""
    if buckets <= 0:
        raise ValueError("buckets must be positive")
    return int(split_key(text)[:8], 16) * buckets // _BUCKET_SPAN


def in_test_fraction(text: str, fraction: float) -> bool:
    """True if the text falls in the first `fraction` of the key space (a hash-based test split)."""
    if not 0.0 <= fraction <= 1.0:
        raise ValueError("fraction must be between 0 and 1")
    return int(split_key(text)[:8], 16) < fraction * _BUCKET_SPAN
