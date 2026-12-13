"""Multinomial Naive Bayes over bags of words."""

import math
import re
from collections import Counter
from functools import lru_cache, partial, reduce
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from bagful.errors import EmptyClassError, ModelMismatchError

LogPriors = Dict[str, float]
LogLikelihoods = Dict[str, Dict[str, float]]

_WORD = re.compile(r"[a-z0-9']+")


@lru_cache(maxsize=4096)
def tokenize(text: str) -> Tuple[str, ...]:
    """Lower-case the text and return its word tokens (runs of letters, digits and apostrophes)."""
    return tuple(_WORD.findall(text.lower()))


def bag_of_words(text: str) -> Counter:
    """Count how often each token occurs in one text."""
    return Counter(tokenize(text))


def tokenize_corpus(texts: Sequence[str]) -> List[Tuple[str, ...]]:
    """Tokenize every text of a corpus; repeated texts hit the tokenizer cache."""
    return [tokenize(text) for text in texts]


def train_multinomial(
    docs: Sequence[Sequence[str]],
    labels: Sequence[str],
    classes: Optional[Sequence[str]] = None,
    alpha: float = 1.0,
) -> Tuple[LogPriors, LogLikelihoods]:
    """
    Trains a multinomial Naive Bayes model on tokenized documents. The class order is the given class list, or the sorted distinct labels when no list is given. The log prior of a class is the natural log of its share of the documents. The vocabulary is every token seen in any document, shared by all classes; the log likelihood of a word for a class is log((count of the word in the class + alpha) / (total tokens of the class + alpha * vocabulary size)). A ValueError is raised when docs and labels differ in length, when there is no document, when alpha is not positive, or when a label is not one of the given classes. A given class that has no document at all raises the package's dedicated empty-class training error instead, naming the first such class in class order.

    Input-Output Arguments
    :param docs: Sequence[Sequence[str]]. The training documents, each already split into tokens.
    :param labels: Sequence[str]. The class label of each document, aligned with docs.
    :param classes: Sequence[str], optional. The classes the model must cover, in the order to use. Defaults to None, which means the sorted distinct labels.
    :param alpha: float, optional. The additive smoothing constant. Must be positive. Defaults to 1.0.
    :return: Tuple[Dict[str, float], Dict[str, Dict[str, float]]]. The log prior of each class, and for each class the log likelihood of every vocabulary word. Both dicts are keyed in class order.
    """
    if len(docs) != len(labels):
        raise ValueError("docs and labels must have the same length")
    if not docs:
        raise ValueError("cannot train on an empty corpus")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    order = list(classes) if classes is not None else sorted(set(labels))
    grouped: Dict[str, List[Sequence[str]]] = {label: [] for label in order}
    for doc, label in zip(docs, labels):
        if label not in grouped:
            raise ValueError(f"label {label!r} is not one of the requested classes")
        grouped[label].append(doc)
    for label in order:
        if not grouped[label]:
            raise EmptyClassError(label)
    vocabulary = sorted(reduce(set.union, (set(doc) for doc in docs), set()))
    priors: Dict[str, float] = {}
    likelihoods: Dict[str, Dict[str, float]] = {}
    for label in order:
        counts = reduce(lambda total, doc: total + Counter(doc), grouped[label], Counter())
        denominator = sum(counts.values()) + alpha * len(vocabulary)
        priors[label] = math.log(len(grouped[label]) / len(docs))
        likelihoods[label] = {
            word: math.log((counts[word] + alpha) / denominator) for word in vocabulary
        }
    return priors, likelihoods


def joint_log_scores(
    priors: LogPriors, likelihoods: LogLikelihoods, tokens: Sequence[str]
) -> Dict[str, float]:
    """Log prior plus the log likelihood of every known token, per class; unknown tokens are skipped."""
    scores = {}
    for label, prior in priors.items():
        table = likelihoods[label]
        scores[label] = prior + sum(table[token] for token in tokens if token in table)
    return scores


def classify(priors: LogPriors, likelihoods: LogLikelihoods, text: str) -> str:
    """Return the class with the highest joint log score; ties go to the class listed first."""
    scores = joint_log_scores(priors, likelihoods, tokenize(text))
    return max(scores, key=scores.__getitem__)


def make_classifier(priors: LogPriors, likelihoods: LogLikelihoods) -> Callable[[str], str]:
    """Bind a trained model into a callable that labels raw text."""
    if set(priors) != set(likelihoods):
        raise ModelMismatchError(list(priors), list(likelihoods))
    return partial(classify, priors, likelihoods)


def class_posteriors(priors: LogPriors, likelihoods: LogLikelihoods, text: str) -> Dict[str, float]:
    """Posterior probability of each class for a raw text, normalized with log-sum-exp."""
    scores = joint_log_scores(priors, likelihoods, tokenize(text))
    top = max(scores.values())
    weights = {label: math.exp(score - top) for label, score in scores.items()}
    total = sum(weights.values())
    return {label: weight / total for label, weight in weights.items()}
