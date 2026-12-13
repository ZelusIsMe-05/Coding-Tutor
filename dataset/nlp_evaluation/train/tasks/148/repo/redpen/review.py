"""Segment-level MT scoring and the post-editing review desk."""

import heapq
import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from redpen.tokens import split_tokens

MAX_ORDER = 4
# References longer than this many tokens get no extra review weight.
LENGTH_CAP = 25


def ngram_counts(tokens: Sequence[str], n: int) -> Counter:
    """Count the n-grams of a token sequence."""
    return Counter(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1))


def clipped_matches(hyp: Sequence[str], ref: Sequence[str], n: int) -> Tuple[int, int]:
    """Return (clipped n-gram matches, number of hypothesis n-grams) for one order."""
    hyp_counts = ngram_counts(hyp, n)
    ref_counts = ngram_counts(ref, n)
    matches = sum(min(count, ref_counts[gram]) for gram, count in hyp_counts.items())
    return matches, max(len(hyp) - n + 1, 0)


def brevity_penalty(hyp_len: int, ref_len: int) -> float:
    """BLEU brevity penalty: 1.0 unless the hypothesis is shorter than the reference."""
    if hyp_len == 0:
        return 0.0
    if hyp_len >= ref_len:
        return 1.0
    return math.exp(1.0 - ref_len / hyp_len)


def sentence_bleu(hyp: Sequence[str], ref: Sequence[str]) -> float:
    """Sentence BLEU up to MAX_ORDER with add-one smoothing on every order above unigrams.

    Unigram precision is not smoothed: a hypothesis without any matching token scores 0.0.
    """
    matches, total = clipped_matches(hyp, ref, 1)
    if matches == 0:
        return 0.0
    log_sum = math.log(matches / total)
    for n in range(2, MAX_ORDER + 1):
        m, t = clipped_matches(hyp, ref, n)
        log_sum += math.log((m + 1) / (t + 1))
    return brevity_penalty(len(hyp), len(ref)) * math.exp(log_sum / MAX_ORDER)


def corpus_bleu(pairs: Iterable[Tuple[Sequence[str], Sequence[str]]]) -> float:
    """Corpus BLEU: n-gram statistics are summed over all segments before taking precisions."""
    matches = [0] * MAX_ORDER
    totals = [0] * MAX_ORDER
    hyp_len = ref_len = 0
    for hyp, ref in pairs:
        hyp_len += len(hyp)
        ref_len += len(ref)
        for n in range(1, MAX_ORDER + 1):
            m, t = clipped_matches(hyp, ref, n)
            matches[n - 1] += m
            totals[n - 1] += t
    if min(matches) == 0:
        return 0.0
    log_sum = sum(math.log(m / t) for m, t in zip(matches, totals))
    return brevity_penalty(hyp_len, ref_len) * math.exp(log_sum / MAX_ORDER)


def review_weight(bleu: float, ref_len: int) -> float:
    """How urgently a segment needs a human post-editor.

    The BLEU deficit (1 - bleu) is scaled by the square root of the reference length,
    capped at LENGTH_CAP tokens, because long bad segments cost readers the most.
    """
    return (1.0 - bleu) * math.sqrt(min(ref_len, LENGTH_CAP))


@dataclass(frozen=True)
class Segment:
    """One translated segment with its reference translation."""

    seg_id: str
    source: str
    hypothesis: str
    reference: str


@dataclass(frozen=True)
class ReviewTicket:
    """A segment handed to a post-editor, with the numbers that justified the choice."""

    seg_id: str
    bleu: float
    weight: float


class ReviewDesk:
    """Collects system output with references and decides what humans post-edit next."""

    def __init__(self) -> None:
        self._segments: Dict[str, Segment] = {}
        self._reviewed: Set[str] = set()

    def add(self, seg_id: str, source: str, hypothesis: str, reference: str) -> None:
        """Register a segment; ids must be unique."""
        if seg_id in self._segments:
            raise ValueError(f"duplicate segment id {seg_id!r}")
        self._segments[seg_id] = Segment(seg_id, source, hypothesis, reference)

    def add_many(self, rows: Iterable[Tuple[str, str, str, str]]) -> int:
        """Register (seg_id, source, hypothesis, reference) rows and return how many were added."""
        added = 0
        for row in rows:
            self.add(*row)
            added += 1
        return added

    def __len__(self) -> int:
        return len(self._segments)

    def __contains__(self, seg_id: str) -> bool:
        return seg_id in self._segments

    def corpus_score(self) -> float:
        """Corpus BLEU of every registered segment, reviewed or not."""
        return corpus_bleu(
            (split_tokens(seg.hypothesis), split_tokens(seg.reference)) for seg in self._segments.values()
        )

    def next_for_review(self, k: int) -> List[ReviewTicket]:
        """
        Picks the k pending segments that most deserve human post-editing, most urgent first. A segment is pending until it has been marked as reviewed. Each pending segment is scored with the project's smoothed sentence-level BLEU on its tokenized hypothesis and reference, and its urgency is the project's review weight, which grows as the score drops and as the reference gets longer. Segments with equal urgency are ordered by segment id. Fewer than k tickets are returned when fewer segments are pending. Raises ValueError if k is smaller than 1.

        Input-Output Arguments
        :param self: ReviewDesk. The desk that holds the registered segments and remembers which ones were reviewed.
        :param k: int. The maximum number of segments to hand out.
        :return: List[ReviewTicket]. One ticket per picked segment with its id, its sentence BLEU and its review weight, most urgent first.
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        heap: List[Tuple[float, str, float]] = []
        for seg_id, segment in self._segments.items():
            if seg_id in self._reviewed:
                continue
            hyp = split_tokens(segment.hypothesis)
            ref = split_tokens(segment.reference)
            bleu = sentence_bleu(hyp, ref)
            heapq.heappush(heap, (-review_weight(bleu, len(ref)), seg_id, bleu))
        tickets = []
        while heap and len(tickets) < k:
            neg_weight, seg_id, bleu = heapq.heappop(heap)
            tickets.append(ReviewTicket(seg_id, bleu, -neg_weight))
        return tickets

    def mark_reviewed(self, seg_id: str) -> None:
        """Record that a post-editor has handled the segment."""
        if seg_id not in self._segments:
            raise KeyError(seg_id)
        self._reviewed.add(seg_id)

    def pending_ids(self) -> List[str]:
        """Ids of the segments not reviewed yet, in registration order."""
        return [seg_id for seg_id in self._segments if seg_id not in self._reviewed]

    def lowest_scoring(self, n: int) -> List[Tuple[str, float]]:
        """The n segments with the lowest sentence BLEU, reviewed or not, as (id, bleu) pairs."""
        scored = (
            (seg_id, sentence_bleu(split_tokens(seg.hypothesis), split_tokens(seg.reference)))
            for seg_id, seg in self._segments.items()
        )
        return heapq.nsmallest(n, scored, key=lambda pair: (pair[1], pair[0]))

    def bootstrap_interval(self, samples: int = 1000, seed: int = 13,
                           confidence: float = 0.95) -> Tuple[float, float]:
        """Percentile bootstrap interval of corpus BLEU, resampling segments with a seeded RNG."""
        if not self._segments:
            raise ValueError("no segments registered")
        rng = random.Random(seed)
        pairs = [(split_tokens(s.hypothesis), split_tokens(s.reference)) for s in self._segments.values()]
        scores = sorted(
            corpus_bleu(rng.choice(pairs) for _ in range(len(pairs))) for _ in range(samples)
        )
        tail = (1.0 - confidence) / 2.0
        low = scores[int(math.floor(tail * (samples - 1)))]
        high = scores[int(math.ceil((1.0 - tail) * (samples - 1)))]
        return low, high
