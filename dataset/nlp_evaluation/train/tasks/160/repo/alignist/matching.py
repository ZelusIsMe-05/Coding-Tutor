"""Greedy partial matching of predicted entity spans against gold spans."""

from typing import Dict, Iterator, Sequence

from alignist.ordering import pair_priority
from alignist.spans import Span, SpanMatch, token_overlap


def _f1(precision: float, recall: float) -> float:
    return 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)


def iter_matches(gold: Sequence[Span], predicted: Sequence[Span]) -> Iterator[SpanMatch]:
    """
    Pairs gold spans with the predicted spans that overlap them, one-to-one, and yields the accepted pairs lazily, in the order they are accepted. Every gold/predicted pair that shares at least one token is a candidate, whatever the two labels are. Candidates are visited in the project's standard priority order for span pairs, with any remaining ties kept in input order (by gold position, then predicted position), and a candidate is accepted only if neither of its spans was used by an earlier accepted pair. Spans are identified by their position, so a span that is listed twice can be matched twice. Nothing is yielded if either list is empty or no spans overlap.

    Input-Output Arguments
    :param gold: Sequence[Span]. The reference spans.
    :param predicted: Sequence[Span]. The system's spans.
    :return: Iterator[SpanMatch]. One match per accepted pair, holding both spans and the number of tokens they share.
    """
    candidates = []
    for gi, gold_span in enumerate(gold):
        for pi, pred_span in enumerate(predicted):
            shared = token_overlap(gold_span, pred_span)
            if shared > 0:
                candidates.append((gi, pi, shared))
    candidates.sort(key=lambda c: pair_priority(gold[c[0]], predicted[c[1]], c[2]))
    used_gold, used_pred = set(), set()
    for gi, pi, shared in candidates:
        if gi in used_gold or pi in used_pred:
            continue
        used_gold.add(gi)
        used_pred.add(pi)
        yield SpanMatch(gold[gi], predicted[pi], shared)


def partial_prf(gold: Sequence[Span], predicted: Sequence[Span]) -> Dict[str, float]:
    """Partial-match precision, recall and F1: each match earns its shared tokens over the span length."""
    credit_p = credit_r = 0.0
    for match in iter_matches(gold, predicted):
        credit_p += match.shared / match.predicted.length
        credit_r += match.shared / match.gold.length
    precision = credit_p / len(predicted) if predicted else 0.0
    recall = credit_r / len(gold) if gold else 0.0
    return {"precision": precision, "recall": recall, "f1": _f1(precision, recall)}
