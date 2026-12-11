"""Multinomial Naive Bayes over bag-of-words features."""

import math
from collections import Counter
from typing import Dict, List, NamedTuple, Optional, Sequence, Tuple

from labelwise.errors import EmptyDocumentError, TrainingDataError
from labelwise.features import tokenize


class NaiveBayesModel(NamedTuple):
    """Trained parameters of a multinomial Naive Bayes classifier.

    `log_priors` maps each label to its natural-log prior; `log_likelihoods` maps each
    label to a dict from every vocabulary word to its natural-log likelihood under that
    label. All labels share the same vocabulary.
    """

    log_priors: Dict[str, float]
    log_likelihoods: Dict[str, Dict[str, float]]
    alpha: float


def fit_naive_bayes(texts: Sequence[str], labels: Sequence[str], alpha: float = 1.0) -> NaiveBayesModel:
    """Train a model with add-alpha smoothing; every text is tokenized with tokenize."""
    if not texts or len(texts) != len(labels):
        raise TrainingDataError(f"got {len(texts)} texts and {len(labels)} labels")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    doc_counts = Counter(labels)
    word_counts: Dict[str, Counter] = {label: Counter() for label in doc_counts}
    for text, label in zip(texts, labels):
        word_counts[label].update(tokenize(text))
    vocabulary = sorted({word for counts in word_counts.values() for word in counts})
    log_priors = {label: math.log(n / len(texts)) for label, n in doc_counts.items()}
    log_likelihoods: Dict[str, Dict[str, float]] = {}
    for label, counts in word_counts.items():
        denominator = sum(counts.values()) + alpha * len(vocabulary)
        log_likelihoods[label] = {
            word: math.log((counts[word] + alpha) / denominator) for word in vocabulary
        }
    return NaiveBayesModel(log_priors, log_likelihoods, alpha)


def top_words(model: NaiveBayesModel, label: str, k: int = 5) -> List[str]:
    """The k most likely words under a label, ties broken alphabetically."""
    table = model.log_likelihoods[label]
    return sorted(table, key=lambda word: (-table[word], word))[:k]


def rank_labels(model: NaiveBayesModel, text: str) -> List[Tuple[str, float]]:
    """
    Scores every label of a trained Naive Bayes model for one document and ranks them. The text is broken into words exactly as the training texts were; words outside the model's vocabulary are skipped, while a known word that occurs several times counts once per occurrence. A label's score is its log prior plus the log likelihood, under that label, of every remaining word. Labels are returned best first, ties broken alphabetically. When no word of the text is known to the model (for example an empty text, or one made only of unknown or ignored words), the document cannot be classified and the project's dedicated error for that situation is raised.

    Input-Output Arguments
    :param model: NaiveBayesModel. A model produced by training.
    :param text: str. The raw document to classify.
    :return: List[Tuple[str, float]]. One (label, log score) pair per label, best first.
    """
    vocabulary = {word for table in model.log_likelihoods.values() for word in table}
    known = [token for token in tokenize(text) if token in vocabulary]
    if not known:
        raise EmptyDocumentError(text)
    ranked = [
        (label, prior + sum(model.log_likelihoods[label][token] for token in known))
        for label, prior in model.log_priors.items()
    ]
    ranked.sort(key=lambda pair: (-pair[1], pair[0]))
    return ranked


def predict(model: NaiveBayesModel, text: str) -> str:
    """Most likely label of a text."""
    return rank_labels(model, text)[0][0]


def predict_all(model: NaiveBayesModel, texts: Sequence[str], fallback: Optional[str] = None) -> List[Optional[str]]:
    """Predict every text; texts that cannot be classified get `fallback`."""
    predictions: List[Optional[str]] = []
    for text in texts:
        try:
            predictions.append(predict(model, text))
        except EmptyDocumentError:
            predictions.append(fallback)
    return predictions


def accuracy(model: NaiveBayesModel, texts: Sequence[str], gold: Sequence[str]) -> float:
    """Share of texts predicted correctly; texts that cannot be classified count as errors."""
    if len(texts) != len(gold):
        raise TrainingDataError(f"got {len(texts)} texts and {len(gold)} gold labels")
    if not texts:
        return 0.0
    hits = sum(pred == label for pred, label in zip(predict_all(model, texts), gold))
    return hits / len(texts)
