"""Queue of transcribed segments waiting for human review, worst first."""

import heapq
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Verdict:
    """A reviewer's decision on one segment."""

    segment_id: str
    wer: float
    accepted: bool


class ReviewQueue:
    """Holds scored ASR segments and hands them to reviewers by priority.

    The segment with the highest word error rate is reviewed first; among equal
    rates the segment with the longer reference goes first, then the smaller id.
    """

    def __init__(self, name: str = "default") -> None:
        self.name = name
        # heapq min-heap of (-wer, -reference_word_count, segment_id) tuples, so the
        # entry at index 0 is always the next segment to review.
        self._pending: List[Tuple[float, int, str]] = []
        self._verdicts: List[Verdict] = []

    def __len__(self) -> int:
        """Number of segments still waiting for review."""
        return len(self._pending)

    def add(self, segment_id: str, reference: str, hypothesis: str) -> float:
        """
        Scores a transcribed segment against its reference transcript and queues it for review. The score is the word error rate: the smallest number of word substitutions, insertions and deletions that turn the reference into the hypothesis, divided by the number of reference words. Words are separated by whitespace and the rate can exceed 1. After the call the segment is pending in this queue: it counts in the queue's length and is handed out in review order, highest rate first, then the longer reference, then the smaller segment id. A reference without any word is rejected with ValueError and nothing is queued.

        Input-Output Arguments
        :param self: ReviewQueue. The queue that keeps the pending segments.
        :param segment_id: str. Identifier of the segment.
        :param reference: str. The correct transcript.
        :param hypothesis: str. The recognizer's transcript.
        :return: float. The segment's word error rate.
        """
        ref_words = reference.split()
        hyp_words = hypothesis.split()
        if not ref_words:
            raise ValueError(f"segment {segment_id!r} has an empty reference")
        previous = list(range(len(hyp_words) + 1))
        for i, ref_word in enumerate(ref_words, start=1):
            current = [i]
            for j, hyp_word in enumerate(hyp_words, start=1):
                substitution = previous[j - 1] + (ref_word != hyp_word)
                current.append(min(previous[j] + 1, current[j - 1] + 1, substitution))
            previous = current
        wer = previous[-1] / len(ref_words)
        heapq.heappush(self._pending, (-wer, -len(ref_words), segment_id))
        return wer

    def peek(self, n: int = 1) -> List[Tuple[str, float]]:
        """The n next segments to review with their WER, without removing them."""
        return [(segment_id, -neg_wer) for neg_wer, _, segment_id in heapq.nsmallest(n, self._pending)]

    def next_segment(self) -> Tuple[str, float]:
        """Remove and return the next segment to review and its WER.

        Raises IndexError when no segment is waiting.
        """
        if not self._pending:
            raise IndexError("no segment is waiting for review")
        neg_wer, _, segment_id = heapq.heappop(self._pending)
        return segment_id, -neg_wer

    def record(self, segment_id: str, wer: float, accepted: bool) -> Verdict:
        """Store a reviewer's decision on a segment taken from the queue."""
        verdict = Verdict(segment_id, wer, accepted)
        self._verdicts.append(verdict)
        return verdict

    def acceptance_rate(self) -> float:
        """Share of recorded verdicts that accepted the transcript; 0.0 before any verdict."""
        if not self._verdicts:
            return 0.0
        return sum(v.accepted for v in self._verdicts) / len(self._verdicts)

    def mean_reviewed_wer(self) -> float:
        """Average WER of the segments that already received a verdict."""
        if not self._verdicts:
            return 0.0
        return sum(v.wer for v in self._verdicts) / len(self._verdicts)

    def summary(self) -> Dict[str, float]:
        """Counts and rates for the queue dashboard."""
        return {
            "pending": float(len(self._pending)),
            "reviewed": float(len(self._verdicts)),
            "acceptance_rate": round(self.acceptance_rate(), 3),
            "mean_reviewed_wer": round(self.mean_reviewed_wer(), 3),
        }
