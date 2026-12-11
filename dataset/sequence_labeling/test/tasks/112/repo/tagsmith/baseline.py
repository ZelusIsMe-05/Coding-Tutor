"""Most-frequent-tag baseline, the classic yardstick for part-of-speech taggers."""

from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

from tagsmith.shapes import guess_tag
from tagsmith.tagset import tag_rank

TaggedSentence = Sequence[Tuple[str, str]]


class TagLexicon:
    """Tag counts per word learned from a tagged corpus, plus a tally of unknown tokens met while tagging."""

    def __init__(self) -> None:
        # lower-cased word -> Counter of the tags it was annotated with
        self.counts: Dict[str, Counter] = defaultdict(Counter)
        # tokens, exactly as written, that were tagged without lexicon support -> occurrences
        self.unknown: Counter = Counter()

    def train(self, sentences: Iterable[TaggedSentence]) -> None:
        """Count every (word, tag) pair of the tagged sentences; words are stored lower-cased."""
        for sentence in sentences:
            for word, tag in sentence:
                self.counts[word.lower()][tag] += 1

    def __contains__(self, word: str) -> bool:
        return word.lower() in self.counts

    def unknown_report(self, n: int = 10) -> List[Tuple[str, int]]:
        """The n most frequent unknown tokens with their counts, ties broken alphabetically."""
        return sorted(self.unknown.items(), key=lambda item: (-item[1], item[0]))[:n]


def tag_tokens(lexicon: TagLexicon, tokens: Sequence[str]) -> List[str]:
    """
    Tags a tokenized sentence with the most-frequent-tag baseline. A token the lexicon knows, looked up the same way the lexicon was trained, receives the tag it was most often annotated with; when several tags are equally frequent, the tag that comes first in the project's tagset order wins. A token the lexicon does not know receives the tag guessed from its surface form, and each such occurrence is added to the lexicon's tally of unknown tokens, keyed by the token exactly as written. Tagging never adds words to the lexicon's tag counts, so an unknown token stays unknown.

    Input-Output Arguments
    :param lexicon: TagLexicon. The trained lexicon; its unknown-token tally is updated in place.
    :param tokens: Sequence[str]. The tokens of one sentence, in order.
    :return: List[str]. One tag per token, in the same order. Empty for an empty sentence.
    """
    tags: List[str] = []
    for token in tokens:
        seen = lexicon.counts.get(token.lower())
        if seen:
            ranked = sorted(seen.items(), key=lambda item: (-item[1], tag_rank(item[0])))
            tags.append(ranked[0][0])
        else:
            lexicon.unknown[token] += 1
            tags.append(guess_tag(token))
    return tags


def tag_corpus(lexicon: TagLexicon, sentences: Iterable[Sequence[str]]) -> List[List[str]]:
    """Tag every tokenized sentence with the baseline."""
    return [tag_tokens(lexicon, sentence) for sentence in sentences]


def token_accuracy(lexicon: TagLexicon, gold: Iterable[TaggedSentence]) -> float:
    """Share of tokens whose baseline tag matches the gold tag (0.0 for an empty corpus)."""
    correct = total = 0
    for sentence in gold:
        predicted = tag_tokens(lexicon, [word for word, _ in sentence])
        correct += sum(guess == tag for guess, (_, tag) in zip(predicted, sentence))
        total += len(sentence)
    return correct / total if total else 0.0
