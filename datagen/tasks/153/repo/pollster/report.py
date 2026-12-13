"""Per-label and aggregate evaluation reports for text classifiers.

The functions take parallel sequences of gold and predicted labels as written by
the classifiers in this package. Labels are always compared in their canonical
spelling, and a prediction equal to the abstention marker means the classifier
declined to choose a label.
"""

from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from pollster.checks import ensure_parallel
from pollster.labels import ABSTAIN, canonical_label
from pollster.metrics import SCORE_PLACES, mean, prf_from_counts, weighted_mean


@dataclass(frozen=True)
class LabelScore:
    """One row of a per-label report.

    Fields, in order: label, precision, recall, f1, n_gold (gold items carrying
    the label) and n_predicted (items the classifier assigned the label to).
    """

    label: str
    precision: float
    recall: float
    f1: float
    n_gold: int
    n_predicted: int


def accuracy(gold: Sequence[str], predicted: Sequence[str]) -> float:
    """Share of items whose prediction equals the gold label; abstentions count as wrong."""
    ensure_parallel(gold, predicted)
    hits = sum(canonical_label(g) == canonical_label(p) for g, p in zip(gold, predicted))
    return round(hits / len(gold), SCORE_PLACES)


def coverage(predicted: Sequence[str]) -> float:
    """Share of predictions that are not abstentions; 0.0 for no predictions."""
    if not predicted:
        return 0.0
    answered = sum(canonical_label(p) != ABSTAIN for p in predicted)
    return round(answered / len(predicted), SCORE_PLACES)


def confusion_counts(gold: Sequence[str], predicted: Sequence[str]) -> Dict[str, Counter]:
    """Nested counts ``table[gold][predicted]`` over canonical labels.

    Abstentions are kept as a column of their own so they show up in error analysis.
    """
    ensure_parallel(gold, predicted)
    table: Dict[str, Counter] = {}
    for g, p in zip(gold, predicted):
        table.setdefault(canonical_label(g), Counter())[canonical_label(p)] += 1
    return table


def top_confusions(
    gold: Sequence[str], predicted: Sequence[str], limit: int = 5
) -> List[Tuple[str, str, int]]:
    """Most frequent (gold, predicted, count) error pairs, most frequent first, then alphabetical."""
    table = confusion_counts(gold, predicted)
    errors = [(g, p, n) for g, row in table.items() for p, n in row.items() if g != p]
    errors.sort(key=lambda item: (-item[2], item[0], item[1]))
    return errors[:limit]


def label_breakdown(
    gold: Sequence[str],
    predicted: Sequence[str],
    min_support: int = 0,
) -> List[LabelScore]:
    """
    Builds the per-label evaluation report of a classifier run. The two label sequences are first validated exactly like every other report input in the package, so misaligned, empty or non-string input is rejected with the package's input error, whose error code and message callers rely on. Labels are compared in the package's canonical spelling, so variants that differ only in case or separators count as one label. A prediction equal to the package's abstention marker counts as a miss for its gold label, but it is not a predicted label and gets no row. Every other label occurring in either sequence gets one row holding its precision, recall and F1 (computed and rounded the way the package scores a single label) and its gold and predicted counts; labels with fewer gold items than min_support are left out. Rows are ordered by F1 (highest first), then by gold count (highest first), then alphabetically by label.

    Input-Output Arguments
    :param gold: Sequence[str]. The true label of each document.
    :param predicted: Sequence[str]. The classifier's label for each document, aligned with gold.
    :param min_support: int, optional. Minimum number of gold items a label needs to be reported. Defaults to 0.
    :return: List[LabelScore]. One row per reported label, best first.
    """
    ensure_parallel(gold, predicted)
    true_pos: Counter = Counter()
    false_pos: Counter = Counter()
    false_neg: Counter = Counter()
    seen = set()
    for raw_gold, raw_pred in zip(gold, predicted):
        expected = canonical_label(raw_gold)
        guess = canonical_label(raw_pred)
        seen.add(expected)
        if guess == ABSTAIN:
            false_neg[expected] += 1
            continue
        seen.add(guess)
        if guess == expected:
            true_pos[expected] += 1
        else:
            false_pos[guess] += 1
            false_neg[expected] += 1
    rows = []
    for label in seen:
        tp, fp, fn = true_pos[label], false_pos[label], false_neg[label]
        if tp + fn < min_support:
            continue
        precision, recall, f1 = prf_from_counts(tp, fp, fn)
        rows.append(LabelScore(label, precision, recall, f1, n_gold=tp + fn, n_predicted=tp + fp))
    rows.sort(key=lambda row: (-row.f1, -row.n_gold, row.label))
    return rows


def macro_average(rows: Sequence[LabelScore]) -> Tuple[float, float, float]:
    """Unweighted mean precision, recall and F1 over the rows."""
    return (
        mean(r.precision for r in rows),
        mean(r.recall for r in rows),
        mean(r.f1 for r in rows),
    )


def weighted_f1(rows: Sequence[LabelScore]) -> float:
    """F1 averaged over the rows, each row weighted by its gold count."""
    return weighted_mean([r.f1 for r in rows], [r.n_gold for r in rows])


def f1_changes(
    baseline: Sequence[LabelScore], candidate: Sequence[LabelScore]
) -> List[Tuple[str, float]]:
    """F1 change per label from baseline to candidate, largest drop first, then by label.

    A label missing from one report counts as F1 0.0 there.
    """
    before = {r.label: r.f1 for r in baseline}
    after = {r.label: r.f1 for r in candidate}
    changes = [
        (label, round(after.get(label, 0.0) - before.get(label, 0.0), SCORE_PLACES))
        for label in before.keys() | after.keys()
    ]
    changes.sort(key=lambda item: (item[1], item[0]))
    return changes


def summarize(gold: Sequence[str], predicted: Sequence[str]) -> Dict[str, float]:
    """Headline numbers of a run: accuracy, coverage, macro F1 and support-weighted F1."""
    rows = label_breakdown(gold, predicted)
    return {
        "accuracy": accuracy(gold, predicted),
        "coverage": coverage(predicted),
        "macro_f1": macro_average(rows)[2],
        "weighted_f1": weighted_f1(rows),
    }


def render_table(rows: Sequence[LabelScore], title: Optional[str] = None) -> str:
    """Fixed-width text table of the rows followed by a macro-average line."""
    width = max([len("label")] + [len(r.label) for r in rows])
    lines = [title] if title else []
    lines.append(
        f"{'label':<{width}}  {'prec':>6}  {'rec':>6}  {'f1':>6}  {'gold':>5}  {'pred':>5}"
    )
    for r in rows:
        lines.append(
            f"{r.label:<{width}}  {r.precision:>6.4f}  {r.recall:>6.4f}  {r.f1:>6.4f}"
            f"  {r.n_gold:>5}  {r.n_predicted:>5}"
        )
    precision, recall, f1 = macro_average(rows)
    lines.append(f"{'macro':<{width}}  {precision:>6.4f}  {recall:>6.4f}  {f1:>6.4f}")
    return "\n".join(lines)
