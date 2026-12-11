"""Streaming triage of an incoming message queue with a trained spam filter.

Messages arrive as tab-separated "id<TAB>text" lines. The functions here turn them
into (id, label, spam probability) verdicts, pick out the ones that need a human,
and compare verdicts with gold labels.
"""

from collections import Counter
from itertools import islice
from typing import Dict, Iterable, Iterator, List, Tuple

from chaffer.features import bag_of_words
from chaffer.model import BinaryNB
from chaffer.units import as_percent, bits_to_probability

Verdict = Tuple[str, str, float]


def parse_queue(lines: Iterable[str]) -> Iterator[Tuple[str, str]]:
    """Yield (message id, text) pairs from "id<TAB>text" lines, skipping blanks and # comments."""
    for line_no, raw in enumerate(lines, 1):
        line = raw.rstrip("\r\n")
        if not line.strip() or line.startswith("#"):
            continue
        doc_id, sep, text = line.partition("\t")
        if not sep or not doc_id.strip():
            raise ValueError(f"line {line_no}: expected 'id<TAB>text'")
        yield doc_id.strip(), text


def batched(items: Iterable, size: int) -> Iterator[list]:
    """Yield consecutive lists of at most `size` items."""
    if size <= 0:
        raise ValueError("size must be positive")
    iterator = iter(items)
    while True:
        chunk = list(islice(iterator, size))
        if not chunk:
            return
        yield chunk


def triage_stream(
    messages: Iterable[Tuple[str, str]],
    model: BinaryNB,
    low: float = 0.2,
    high: float = 0.8,
) -> Iterator[Verdict]:
    """
    Lazily classifies a stream of (message id, text) pairs with a trained spam filter. Each text is turned into the same bag-of-words features the filter is trained on and scored by the filter's log-odds, and that score is converted into the probability that the message is spam. A message is labelled "spam" when the probability is at least `high`, "ham" when it is at most `low`, and "hold" otherwise. Messages whose text yields no features at all are skipped without producing a verdict. Verdicts come out one at a time in input order, so the input may be an endless stream. A ValueError is raised when iteration starts unless 0 <= low < high <= 1.

    Input-Output Arguments
    :param messages: Iterable[Tuple[str, str]]. The (message id, raw text) pairs to classify.
    :param model: BinaryNB. The trained filter whose positive class is spam.
    :param low: float, optional. Probability at or below which a message is ham. Defaults to 0.2.
    :param high: float, optional. Probability at or above which a message is spam. Defaults to 0.8.
    :return: Iterator[Verdict]. (message id, label, spam probability) triples, one per scored message.
    """
    if not 0.0 <= low < high <= 1.0:
        raise ValueError(f"need 0 <= low < high <= 1, got low={low}, high={high}")
    for doc_id, text in messages:
        counts = bag_of_words(text)
        if not counts:
            continue
        p_spam = bits_to_probability(model.log_odds(counts))
        if p_spam >= high:
            label = "spam"
        elif p_spam <= low:
            label = "ham"
        else:
            label = "hold"
        yield doc_id, label, p_spam


def held_for_review(verdicts: Iterable[Verdict]) -> List[str]:
    """Ids of the held messages, most uncertain (closest to 0.5) first."""
    held = [(abs(p - 0.5), doc_id) for doc_id, label, p in verdicts if label == "hold"]
    return [doc_id for _, doc_id in sorted(held)]


def confusion_counts(verdicts: Iterable[Verdict], gold: Dict[str, bool]) -> Counter:
    """Count (gold label, predicted label) pairs; gold is True for spam."""
    table: Counter = Counter()
    for doc_id, label, _ in verdicts:
        if doc_id in gold:
            table[("spam" if gold[doc_id] else "ham", label)] += 1
    return table


def precision_recall_f1(table: Counter) -> Tuple[float, float, float]:
    """Precision, recall and F1 of the spam label; held messages count as not flagged."""
    tp = table[("spam", "spam")]
    fp = table[("ham", "spam")]
    fn = sum(n for (gold, pred), n in table.items() if gold == "spam" and pred != "spam")
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def format_verdicts(verdicts: Iterable[Verdict]) -> Iterator[str]:
    """Render verdicts as report lines with the probability shown as a percentage."""
    for doc_id, label, p in verdicts:
        yield f"{doc_id}\t{label}\t{as_percent(p):.1f}%"
