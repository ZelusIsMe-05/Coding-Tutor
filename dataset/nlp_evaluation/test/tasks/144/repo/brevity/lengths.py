"""Reference-length conventions shared by the BLEU scorers."""

import math
from typing import Sequence


def effective_ref_length(hyp_len: int, ref_lens: Sequence[int]) -> int:
    """The reference length closest to the hypothesis length; on a tie the shorter reference wins."""
    if not ref_lens:
        raise ValueError("at least one reference length is needed")
    return min(ref_lens, key=lambda n: (abs(n - hyp_len), n))


def brevity_penalty(hyp_len: int, ref_len: int) -> float:
    """BLEU brevity penalty: 1.0 when the hypothesis is longer than the reference, else exp(1 - ref/hyp)."""
    if hyp_len == 0:
        return 0.0
    return 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / hyp_len)
