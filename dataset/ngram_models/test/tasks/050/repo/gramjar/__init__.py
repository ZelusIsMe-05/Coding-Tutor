"""gramjar: n-gram counting and compact JSON snapshots of count tables."""

from gramjar.counting import count_ngrams
from gramjar.snapshot import decode_snapshot, encode_snapshot

__all__ = ["count_ngrams", "decode_snapshot", "encode_snapshot"]
