"""Span-level agreement between two annotators of the same documents."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Iterable, List, NamedTuple, Tuple

from concordia.config import MIN_OVERLAP
from concordia.spans import Span
from concordia.tagset import canonical_label

# Labels annotators use to flag doubts or leave notes; they never take part in agreement.
IGNORED_LABELS = frozenset({"UNSURE", "NOTE", "SKIP"})


class SpanPair(NamedTuple):
    """Two spans judged to mark the same mention: first, second and their overlap score."""

    first: Span
    second: Span
    overlap: float


@dataclass
class AgreementReport:
    """Result of comparing two annotators.

    Fields: pairs (matched SpanPairs), only_first and only_second (spans marked by one side only).
    """

    pairs: List[SpanPair] = field(default_factory=list)
    only_first: List[Span] = field(default_factory=list)
    only_second: List[Span] = field(default_factory=list)

    @staticmethod
    def _share(part: int, whole: int) -> float:
        return part / whole if whole else 1.0

    @property
    def precision(self) -> float:
        """Share of the second annotator's spans that were matched."""
        return self._share(len(self.pairs), len(self.pairs) + len(self.only_second))

    @property
    def recall(self) -> float:
        """Share of the first annotator's spans that were matched."""
        return self._share(len(self.pairs), len(self.pairs) + len(self.only_first))

    @property
    def f1(self) -> float:
        """Harmonic mean of precision and recall; 1.0 when neither side marked anything."""
        total = 2 * len(self.pairs) + len(self.only_first) + len(self.only_second)
        return self._share(2 * len(self.pairs), total)

    @classmethod
    def combine(cls, reports: Iterable["AgreementReport"]) -> "AgreementReport":
        """Pool several reports (for example one per batch of documents) into one."""
        pooled = cls()
        for report in reports:
            pooled.pairs.extend(report.pairs)
            pooled.only_first.extend(report.only_first)
            pooled.only_second.extend(report.only_second)
        return pooled


def match_annotators(first: Iterable[Span], second: Iterable[Span], labelled: bool = True) -> AgreementReport:
    """
    Pairs up the spans that two annotators marked in the same documents. Labels are compared after mapping them to the project's canonical tags, and spans whose label only records a doubt or a note are left out of the comparison entirely. Two spans can be paired when they belong to the same document, overlap at least as much as the project requires under its overlap measure, and, when labelled is true, carry the same tag. Every span is used at most once: candidate pairs are taken greedily from the largest overlap down, ties going to the pair whose first-annotator span comes earlier in document order, then to the earlier second-annotator span. Pairs (ordered by their first span) and the leftover spans of each side are reported in document order: by document, then start, then end.

    Input-Output Arguments
    :param first: Iterable[Span]. The spans of the first annotator, in any order.
    :param second: Iterable[Span]. The spans of the second annotator, in any order.
    :param labelled: bool, optional. Whether paired spans must carry the same tag. Defaults to True.
    :return: AgreementReport. The matched pairs with their overlap scores, and the spans that only the first or only the second annotator marked.
    """
    left = sorted(span for span in first if canonical_label(span.label) not in IGNORED_LABELS)
    right = sorted(span for span in second if canonical_label(span.label) not in IGNORED_LABELS)
    candidates: List[Tuple[float, int, int]] = []
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            if labelled and canonical_label(a.label) != canonical_label(b.label):
                continue
            score = Span.overlap(a, b)
            if score >= MIN_OVERLAP:
                candidates.append((-score, i, j))
    candidates.sort()
    used_left, used_right = set(), set()
    pairs: List[SpanPair] = []
    for neg_score, i, j in candidates:
        if i in used_left or j in used_right:
            continue
        used_left.add(i)
        used_right.add(j)
        pairs.append(SpanPair(left[i], right[j], -neg_score))
    pairs.sort(key=lambda pair: pair.first)
    only_first = [span for i, span in enumerate(left) if i not in used_left]
    only_second = [span for j, span in enumerate(right) if j not in used_right]
    return AgreementReport(pairs, only_first, only_second)


def label_confusion(report: AgreementReport) -> Counter:
    """Count (first tag, second tag) combinations over the matched pairs, using canonical tags."""
    return Counter(
        (canonical_label(pair.first.label), canonical_label(pair.second.label)) for pair in report.pairs
    )


def format_report(report: AgreementReport) -> str:
    """One-line human-readable summary of a report."""
    return (
        f"matched={len(report.pairs)} only_first={len(report.only_first)} "
        f"only_second={len(report.only_second)} P={report.precision:.3f} "
        f"R={report.recall:.3f} F1={report.f1:.3f}"
    )
