"""Scores used to choose between alternative segmentations of unspaced text."""

import math
from typing import Iterable, Mapping

UNKNOWN_BASE = -1.0
UNKNOWN_PER_CHAR = -2.0


def piece_score(piece: str, counts: Mapping[str, int]) -> float:
    """Score of reading `piece` as one word, higher is better (MMSEG-style). A known word (positive
    count) scores len(piece) ** 2 + log10(count), favouring long and frequent words; an unknown
    piece scores -1 - 2 * len(piece), so an unknown run is kept whole rather than split."""
    count = counts.get(piece, 0)
    if count > 0:
        return len(piece) ** 2 + math.log10(count)
    return UNKNOWN_BASE + UNKNOWN_PER_CHAR * len(piece)


def segmentation_score(pieces: Iterable[str], counts: Mapping[str, int]) -> float:
    """Total score of a segmentation: the sum of its piece scores."""
    return sum(piece_score(piece, counts) for piece in pieces)
