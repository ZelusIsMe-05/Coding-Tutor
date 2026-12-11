"""Next-word prediction on top of bigram counts."""

from typing import List, Sequence, Tuple

from kenning.counts import EOS, BigramCounts


def _prediction_key(item: Tuple[str, float]) -> Tuple[float, int, str]:
    """Sort key for predictions: most probable first, then shorter words, then alphabetical."""
    word, probability = item
    return (-probability, len(word), word)


def next_words(counts: BigramCounts, history: Sequence[str], k: int = 3,
               min_prob: float = 0.0) -> List[Tuple[str, float]]:
    """
    Predicts the most likely next words after a history of tokens. Only the last token of the history matters; an empty history asks for the first word of a sentence. Every word the counts know, the end-of-sentence marker included, is scored with the counts' smoothed bigram probability (so changing the counts' smoothing constant changes the scores). Words scoring below min_prob are dropped and the rest are ranked with the project's standard ordering for predictions, which also decides between equally probable words.

    Input-Output Arguments
    :param counts: BigramCounts. The trained bigram counts.
    :param history: Sequence[str]. The tokens typed so far, oldest first. May be empty.
    :param k: int, optional. The maximum number of predictions; a value below 1 raises ValueError. Defaults to 3.
    :param min_prob: float, optional. The smallest probability a prediction may have. Defaults to 0.0.
    :return: List[Tuple[str, float]]. Up to k (word, probability) pairs, best first.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    context = history[-1] if history else None
    scored = []
    for word in counts.vocabulary:
        probability = counts.prob(context, word)
        if probability >= min_prob:
            scored.append((word, probability))
    scored.sort(key=_prediction_key)
    return scored[:k]


def complete(counts: BigramCounts, history: Sequence[str], max_words: int = 10) -> List[str]:
    """Greedily extend a history with the best prediction until the end marker or max_words."""
    words = list(history)
    added: List[str] = []
    while len(added) < max_words:
        best, _ = next_words(counts, words, k=1)[0]
        if best == EOS:
            break
        words.append(best)
        added.append(best)
    return added


def format_predictions(predictions: Sequence[Tuple[str, float]], digits: int = 3) -> str:
    """Render predictions as 'word (p)' items separated by commas."""
    return ", ".join(f"{word} ({probability:.{digits}f})" for word, probability in predictions)
