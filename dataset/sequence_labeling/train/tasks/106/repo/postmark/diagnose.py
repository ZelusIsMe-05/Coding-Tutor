"""Locate and summarize a tagger's mistakes against a gold FlatCorpus."""

from bisect import bisect_right
from collections import Counter
from typing import Iterable, List, NamedTuple, Sequence, Tuple

from postmark.corpus import FlatCorpus
from postmark.tagset import UPOS


class TagError(NamedTuple):
    """One wrongly tagged token, located by sentence index and position within the sentence."""

    sentence: int
    position: int
    word: str
    gold: str
    predicted: str


def tag_errors(corpus: FlatCorpus, predicted: Sequence[str]) -> List[TagError]:
    """
    Lists every token whose predicted part-of-speech tag differs from the gold tag stored in the corpus. `predicted` holds one tag string per token of the whole corpus, in corpus order, and is compared with the gold tag exactly as given. Each mismatch is reported with the index of its sentence and its position inside that sentence (both counted from 0), the word, the gold tag and the predicted tag. Records come in corpus order. Raises ValueError if the number of predicted tags differs from the number of tokens in the corpus.

    Input-Output Arguments
    :param corpus: FlatCorpus. The gold-tagged corpus.
    :param predicted: Sequence[str]. The tagger's output, one tag per corpus token.
    :return: List[TagError]. One record per wrongly tagged token; empty if every tag is right.
    """
    if len(predicted) != len(corpus.words):
        raise ValueError(f"expected {len(corpus.words)} predicted tags, got {len(predicted)}")
    errors = []
    for i, guess in enumerate(predicted):
        gold = UPOS[corpus.tag_ids[i]]
        if guess == gold:
            continue
        k = bisect_right(corpus.bounds, i)
        start = corpus.bounds[k - 1] if k else 0
        errors.append(TagError(k, i - start, corpus.words[i], gold, guess))
    return errors


def confusions(errors: Iterable[TagError]) -> Counter:
    """Count (gold, predicted) tag pairs over a list of errors."""
    return Counter((e.gold, e.predicted) for e in errors)


def worst_sentences(errors: Iterable[TagError], n: int = 3) -> List[Tuple[int, int]]:
    """The n sentences with the most errors as (sentence index, error count), ties by index."""
    per_sentence = Counter(e.sentence for e in errors)
    return sorted(per_sentence.items(), key=lambda item: (-item[1], item[0]))[:n]
