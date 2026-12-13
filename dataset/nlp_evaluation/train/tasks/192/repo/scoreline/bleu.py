"""Corpus-level BLEU from accumulated sufficient statistics.

Each system's running statistics are kept as one flat list of integers::

    [hyp_len, ref_len, match_1, total_1, match_2, total_2, ..., match_N, total_N]

so the clipped matches and the number of hypothesis n-grams of order n sit at
positions 2 * n and 2 * n + 1. Scores are never averaged over segments: corpus
BLEU is computed once from the summed statistics, as in the original definition.
"""

import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

from scoreline.report import format_delta, format_ranking

# Numbers keep their decimal points and thousands separators; every other
# punctuation mark becomes a token of its own.
_TOKEN = re.compile(r"\d+(?:[.,]\d+)+|\w+|[^\w\s]")


def split_tokens(text: str, lowercase: bool = False) -> List[str]:
    """Tokenize the way scoreline scores text: punctuation marks become separate tokens,
    except decimal points and thousands separators inside numbers ('3.5', '1,000').
    """
    if lowercase:
        text = text.lower()
    return _TOKEN.findall(text)


def closest_ref_length(hyp_len: int, ref_lens: Sequence[int]) -> int:
    """Effective reference length: the one closest to `hyp_len`, the shorter one on a tie."""
    if not ref_lens:
        raise ValueError("at least one reference length is needed")
    return min(ref_lens, key=lambda length: (abs(length - hyp_len), length))


def stats_width(max_order: int) -> int:
    """Length of a statistics row for n-grams up to `max_order`."""
    return 2 + 2 * max_order


def brevity_penalty(hyp_len: int, ref_len: int) -> float:
    """BLEU brevity penalty: 1 when the hypotheses are longer, exp(1 - r / c) otherwise."""
    if hyp_len == 0:
        return 0.0
    if hyp_len > ref_len:
        return 1.0
    return math.exp(1 - ref_len / hyp_len)


def bleu_from_stats(row: Sequence[int], max_order: int, smooth: bool = False) -> float:
    """BLEU in [0, 1] from one statistics row laid out as described in the module docstring.

    With `smooth`, orders above 1 get one extra match and one extra n-gram (add-one smoothing).
    """
    if len(row) != stats_width(max_order):
        raise ValueError("statistics row does not match max_order")
    log_sum = 0.0
    for n in range(1, max_order + 1):
        matches, total = row[2 * n], row[2 * n + 1]
        if smooth and n > 1:
            matches, total = matches + 1, total + 1
        if matches == 0 or total == 0:
            return 0.0
        log_sum += math.log(matches / total)
    return brevity_penalty(row[0], row[1]) * math.exp(log_sum / max_order)


class BleuLedger:
    """Running BLEU statistics for several systems translating the same test set."""

    def __init__(self, max_order: int = 4, lowercase: bool = False) -> None:
        if max_order < 1:
            raise ValueError("max_order must be at least 1")
        self._max_order = max_order
        self._lowercase = lowercase
        width = stats_width(max_order)
        self._sums: Dict[str, List[int]] = defaultdict(lambda: [0] * width)

    def systems(self) -> List[str]:
        """Names of the systems that have accumulated at least one segment, sorted."""
        return sorted(self._sums)

    def accumulate(self, system: str, hypothesis: str, references: Sequence[str]) -> None:
        """
        Adds one test-set segment to a system's running BLEU statistics. The hypothesis and every reference are tokenized the way the ledger scores text, with case folded only when the ledger was created case-insensitive. The hypothesis length and the effective reference length, chosen among the references the same way as everywhere in the package, are added to the system's lengths. For every n-gram order up to the ledger's maximum, the number of hypothesis n-grams found in the references (each distinct n-gram clipped to its highest count in any single reference) and the number of hypothesis n-grams of that order are added to that order's totals, in the ledger's statistics layout. A segment without references is rejected with ValueError before anything is recorded, so a new system does not appear in the ledger.

        Input-Output Arguments
        :param self: BleuLedger. The ledger that holds the per-system statistics and the scoring options.
        :param system: str. Name of the MT system that produced the hypothesis.
        :param hypothesis: str. The system's translation of the segment.
        :param references: Sequence[str]. One or more reference translations of the segment.
        :return: None. The statistics are added to the ledger in place.
        """
        if not references:
            raise ValueError("a segment needs at least one reference")
        hyp = split_tokens(hypothesis, self._lowercase)
        refs = [split_tokens(ref, self._lowercase) for ref in references]
        row = self._sums[system]
        row[0] += len(hyp)
        row[1] += closest_ref_length(len(hyp), [len(ref) for ref in refs])
        for n in range(1, self._max_order + 1):
            hyp_counts = Counter(tuple(hyp[i:i + n]) for i in range(len(hyp) - n + 1))
            ceiling: Counter = Counter()
            for ref in refs:
                ceiling |= Counter(tuple(ref[i:i + n]) for i in range(len(ref) - n + 1))
            row[2 * n] += sum((hyp_counts & ceiling).values())
            row[2 * n + 1] += max(len(hyp) - n + 1, 0)

    def accumulate_corpus(self, system: str, hypotheses: Iterable[str],
                          references: Iterable[Sequence[str]]) -> int:
        """Accumulate aligned segments; `references` holds the reference list of each segment.

        Returns the number of segments added. Raises ValueError when the two lengths differ.
        """
        hypotheses, references = list(hypotheses), list(references)
        if len(hypotheses) != len(references):
            raise ValueError("every hypothesis needs its own list of references")
        for hypothesis, refs in zip(hypotheses, references):
            self.accumulate(system, hypothesis, refs)
        return len(hypotheses)

    def stats(self, system: str) -> Dict[str, object]:
        """Decoded statistics of one system: both lengths plus per-order matches and totals."""
        if system not in self._sums:
            raise KeyError(system)
        row = self._sums[system]
        orders = range(1, self._max_order + 1)
        return {
            "hyp_len": row[0],
            "ref_len": row[1],
            "matches": [row[2 * n] for n in orders],
            "totals": [row[2 * n + 1] for n in orders],
        }

    def length_ratio(self, system: str) -> float:
        """Hypothesis length divided by effective reference length; 0.0 before any reference."""
        row = self._sums.get(system)
        if row is None:
            raise KeyError(system)
        return row[0] / row[1] if row[1] else 0.0

    def corpus_bleu(self, system: str, smooth: bool = False) -> float:
        """Corpus BLEU of one system on the 0-100 scale."""
        if system not in self._sums:
            raise KeyError(system)
        return 100.0 * bleu_from_stats(self._sums[system], self._max_order, smooth)

    def merge(self, other: "BleuLedger") -> None:
        """Add the statistics of another ledger, e.g. one scored on another shard of the test set."""
        if (other._max_order, other._lowercase) != (self._max_order, self._lowercase):
            raise ValueError("cannot merge ledgers with different settings")
        for system, row in other._sums.items():
            mine = self._sums[system]
            for i, value in enumerate(row):
                mine[i] += value

    def forget(self, system: str) -> None:
        """Drop every statistic of one system; unknown systems are ignored."""
        self._sums.pop(system, None)

    def ranking(self, smooth: bool = False) -> List[Tuple[str, float]]:
        """Systems by corpus BLEU, best first, ties broken by name."""
        scored = [(name, self.corpus_bleu(name, smooth)) for name in self._sums]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def report(self, smooth: bool = False) -> List[str]:
        """Ranking rendered as aligned text lines for the evaluation log."""
        return format_ranking(self.ranking(smooth))


def sentence_bleu(hypothesis: str, references: Sequence[str], max_order: int = 4,
                  lowercase: bool = False) -> float:
    """Smoothed BLEU of a single segment on the 0-100 scale, for quick inspection only."""
    ledger = BleuLedger(max_order=max_order, lowercase=lowercase)
    ledger.accumulate("segment", hypothesis, references)
    return ledger.corpus_bleu("segment", smooth=True)


def compare_systems(ledger: BleuLedger, system_a: str, system_b: str) -> str:
    """Describe the corpus BLEU difference between two systems of the same ledger."""
    delta = ledger.corpus_bleu(system_a) - ledger.corpus_bleu(system_b)
    return format_delta(system_a, system_b, delta)
