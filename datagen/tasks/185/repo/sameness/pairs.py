"""Pairwise judging of record names into match / review / distinct verdicts."""

import enum
from typing import Dict, Iterable, List, Tuple

# Floors tuned on the vendor-dedup audit; change them only together with the audit report.
_MATCH_FLOOR = 0.86
_REVIEW_FLOOR = 0.72


class Verdict(enum.Enum):
    """Outcome of comparing two names."""

    MATCH = "match"
    REVIEW = "review"
    DISTINCT = "distinct"


def _squash(text: str) -> str:
    """Case-fold, drop punctuation and collapse runs of whitespace to one space."""
    kept = "".join(ch for ch in text.casefold() if ch.isalnum() or ch.isspace())
    return " ".join(kept.split())


def _levenshtein(a: str, b: str) -> int:
    """Plain unit-cost edit distance."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


class PairJudge:
    """Sorts candidate duplicate pairs into verdict bands by name similarity."""

    def __init__(self, match_floor: float = _MATCH_FLOOR, review_floor: float = _REVIEW_FLOOR) -> None:
        if not 0.0 <= review_floor <= match_floor <= 1.0:
            raise ValueError("floors must satisfy 0 <= review_floor <= match_floor <= 1")
        # (floor, verdict) pairs, highest floor first; the last band catches everything.
        self._bands: Tuple[Tuple[float, Verdict], ...] = (
            (match_floor, Verdict.MATCH),
            (review_floor, Verdict.REVIEW),
            (0.0, Verdict.DISTINCT),
        )

    def similarity(self, left: str, right: str) -> float:
        """Return 1 - edit distance / longer length on squashed names; 1.0 when both are empty."""
        a, b = _squash(left), _squash(right)
        longest = max(len(a), len(b))
        if longest == 0:
            return 1.0
        return 1.0 - _levenshtein(a, b) / longest

    def bucket_pairs(self, pairs: Iterable[Tuple[str, str]]) -> Dict[Verdict, List[Tuple[str, str]]]:
        """
        Sorts candidate name pairs into verdict buckets. Each pair is scored with the judge's name similarity, which ignores case, punctuation and extra spaces, and is put in the bucket of the highest verdict whose floor the score reaches (a score equal to a floor reaches it). The floors are the ones this judge was configured with, which are the project's audited defaults unless they were overridden. The result always has one key per verdict, from the strictest to the loosest, even when a bucket is empty. Inside a bucket, pairs go from the most similar to the least similar; pairs with equal scores keep their input order. Pairs are returned exactly as given.

        Input-Output Arguments
        :param self: PairJudge. The judge that holds the verdict floors and the similarity measure.
        :param pairs: Iterable of (str, str). The candidate pairs of names to judge.
        :return: Dict[Verdict, List[Tuple[str, str]]]. The pairs in each verdict bucket, most similar first.
        """
        buckets = {verdict: [] for _, verdict in self._bands}
        for left, right in pairs:
            score = self.similarity(left, right)
            for floor, verdict in self._bands:
                if score >= floor:
                    buckets[verdict].append((score, (left, right)))
                    break
        return {
            verdict: [pair for _, pair in sorted(scored, key=lambda item: -item[0])]
            for verdict, scored in buckets.items()
        }

    def tally(self, pairs: Iterable[Tuple[str, str]]) -> Dict[str, int]:
        """Count the pairs per verdict, keyed by the verdict's string value."""
        return {verdict.value: len(found) for verdict, found in self.bucket_pairs(pairs).items()}
