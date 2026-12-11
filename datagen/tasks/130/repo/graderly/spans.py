"""Span-level matching and corpus F-score for entity recognition output."""

from typing import Dict, Iterable, List, NamedTuple, Sequence, Tuple

from graderly.counts import MatchCounts
from graderly.labels import canonical_label

# A prediction must share this fraction of the longer span's characters to count as a hit.
MIN_OVERLAP = 0.6

# Entity types the benchmark scores; spans with any other label are ignored on both sides.
EVALUATED_LABELS = frozenset({"PER", "ORG", "LOC"})


class Span(NamedTuple):
    """Character range [start, end) labelled with an entity type."""

    start: int
    end: int
    label: str

    @property
    def length(self) -> int:
        return self.end - self.start


def overlap_ratio(a: Span, b: Span) -> float:
    """Characters shared by two spans divided by the length of the longer one; 0.0 if disjoint."""
    shared = min(a.end, b.end) - max(a.start, b.start)
    longest = max(a.length, b.length)
    if shared <= 0 or longest <= 0:
        return 0.0
    return shared / longest


def parse_spans(text: str) -> List[Span]:
    """Parse whitespace-separated 'start-end:LABEL' items, e.g. '0-5:PER 9-15:LOC'."""
    spans = []
    for item in text.split():
        bounds, _, label = item.partition(":")
        start, _, end = bounds.partition("-")
        span = Span(int(start), int(end), label)
        if span.length <= 0 or not label:
            raise ValueError(f"bad span item: {item!r}")
        spans.append(span)
    return spans


class SpanScorer:
    """Accumulates span matches over a corpus and reports precision, recall and F-beta."""

    def __init__(self, beta: float = 1.0) -> None:
        self._totals = MatchCounts()
        self.beta = beta

    @property
    def beta(self) -> float:
        """Weight of recall relative to precision in the F-score."""
        return self._beta

    @beta.setter
    def beta(self, value: float) -> None:
        if value <= 0:
            raise ValueError("beta must be positive")
        self._beta = float(value)

    @property
    def totals(self) -> MatchCounts:
        """Counts accumulated over every document added so far."""
        return self._totals

    def add_document(self, gold: Sequence[Span], predicted: Sequence[Span]) -> MatchCounts:
        """
        Scores one document's predicted entity spans against its gold spans and adds the result to the running corpus totals. Labels are first mapped to the project's canonical tag set, and spans whose canonical label is not one of the entity types the benchmark evaluates are ignored on both sides. Predictions are then matched in the order given: each one takes the first not-yet-matched gold span that has the same label and that it overlaps at least as much as the project's minimum overlap, measured with the project's overlap ratio. Each gold span is matched at most once. Matched predictions are true positives, the other kept predictions are false positives and the unmatched kept gold spans are false negatives.

        Input-Output Arguments
        :param self: SpanScorer. The scorer that holds the running corpus totals.
        :param gold: Sequence[Span]. The reference spans of the document.
        :param predicted: Sequence[Span]. The system's spans for the same document.
        :return: MatchCounts. The counts of this document alone.
        """
        gold_spans = [span._replace(label=canonical_label(span.label)) for span in gold]
        pred_spans = [span._replace(label=canonical_label(span.label)) for span in predicted]
        gold_spans = [span for span in gold_spans if span.label in EVALUATED_LABELS]
        pred_spans = [span for span in pred_spans if span.label in EVALUATED_LABELS]
        matched = [False] * len(gold_spans)
        tp = 0
        for pred in pred_spans:
            for i, ref in enumerate(gold_spans):
                if not matched[i] and ref.label == pred.label and overlap_ratio(ref, pred) >= MIN_OVERLAP:
                    matched[i] = True
                    tp += 1
                    break
        counts = MatchCounts(tp=tp, fp=len(pred_spans) - tp, fn=len(gold_spans) - tp)
        self._totals += counts
        return counts

    @property
    def f_score(self) -> float:
        """Corpus-level F-beta over every document added so far."""
        return self._totals.f_beta(self.beta)

    def reset(self) -> None:
        """Forget every document added so far."""
        self._totals = MatchCounts()

    def summary(self) -> Dict[str, float]:
        """Precision, recall and F-beta of the corpus, rounded to four decimals."""
        totals = self._totals
        return {
            "precision": round(totals.precision, 4),
            "recall": round(totals.recall, 4),
            "f": round(self.f_score, 4),
        }


def score_corpus(documents: Iterable[Tuple[Sequence[Span], Sequence[Span]]], beta: float = 1.0) -> float:
    """F-beta of a whole corpus given (gold, predicted) span lists per document."""
    scorer = SpanScorer(beta=beta)
    for gold, predicted in documents:
        scorer.add_document(gold, predicted)
    return scorer.f_score
