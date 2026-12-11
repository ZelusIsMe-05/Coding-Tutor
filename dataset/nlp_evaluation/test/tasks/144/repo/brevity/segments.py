"""Tokenized hypothesis/reference segments and the n-gram statistics behind corpus BLEU."""

import math
from collections import Counter
from typing import List, NamedTuple, Sequence, Tuple

from brevity.lengths import brevity_penalty, effective_ref_length

Tokens = Tuple[str, ...]


class Segment(NamedTuple):
    """One system output (`hyp`) with every reference translation it is scored against (`refs`)."""

    hyp: Tokens
    refs: Tuple[Tokens, ...]
    seg_id: str = ""

    @classmethod
    def from_text(cls, hyp: str, refs: Sequence[str], seg_id: str = "") -> "Segment":
        """Build a segment from whitespace-tokenized strings."""
        return cls(tuple(hyp.split()), tuple(tuple(ref.split()) for ref in refs), seg_id)

    def ngram_stats(self, max_order: int = 4) -> Tuple[List[int], List[int], int, int]:
        """
        Computes the sufficient statistics that corpus BLEU sums over segments. For every n-gram order from 1 to max_order it counts the clipped matches, where each distinct hypothesis n-gram is credited at most as many times as it occurs in any single reference, and the total number of hypothesis n-grams of that order, which is zero when the hypothesis is shorter than the order. It also returns the hypothesis length and the effective reference length, the one reference length that the brevity penalty should compare against, chosen the same way as everywhere else in the toolkit. Raises ValueError if max_order is smaller than 1 or the segment has no reference.

        Input-Output Arguments
        :param self: Segment. A tokenized hypothesis together with its tokenized references.
        :param max_order: int, optional. The highest n-gram order to count. Defaults to 4.
        :return: Tuple[List[int], List[int], int, int]. The clipped matches per order, the totals per order, the hypothesis length and the effective reference length.
        """
        if max_order < 1:
            raise ValueError("max_order must be at least 1")
        if not self.refs:
            raise ValueError("a segment needs at least one reference")
        matches, totals = [], []
        for n in range(1, max_order + 1):
            hyp_counts = Counter(self.hyp[i:i + n] for i in range(len(self.hyp) - n + 1))
            ceiling: Counter = Counter()
            for ref in self.refs:
                ceiling |= Counter(ref[i:i + n] for i in range(len(ref) - n + 1))
            matches.append(sum(min(count, ceiling[gram]) for gram, count in hyp_counts.items()))
            totals.append(max(len(self.hyp) - n + 1, 0))
        ref_len = effective_ref_length(len(self.hyp), [len(ref) for ref in self.refs])
        return matches, totals, len(self.hyp), ref_len


def corpus_bleu(segments: Sequence[Segment], max_order: int = 4) -> float:
    """Corpus BLEU: summed n-gram statistics, geometric mean of the precisions, one brevity penalty."""
    matches, totals = [0] * max_order, [0] * max_order
    hyp_len = ref_len = 0
    for segment in segments:
        seg_matches, seg_totals, seg_hyp, seg_ref = segment.ngram_stats(max_order)
        matches = [a + b for a, b in zip(matches, seg_matches)]
        totals = [a + b for a, b in zip(totals, seg_totals)]
        hyp_len += seg_hyp
        ref_len += seg_ref
    if hyp_len == 0 or min(matches) == 0:
        return 0.0
    log_precision = sum(math.log(m / t) for m, t in zip(matches, totals)) / max_order
    return brevity_penalty(hyp_len, ref_len) * math.exp(log_precision)
