"""Tag transition statistics for the HMM tagger, with plain-text renderers."""

from collections import Counter
from string import Template
from typing import Iterable, Sequence

from trellis.corpus import Token

_INTERPOLATION = 0.9
_TOKEN_TEMPLATE = Template("$word/$tag")


def transition_weight(count: int, row_total: int, n_tags: int) -> float:
    """Smoothed transition probability: 0.9 of the relative frequency plus 0.1 of a uniform share.

    A row with no observed transitions gets the plain uniform share 1 / n_tags.
    """
    uniform = 1.0 / n_tags
    if row_total == 0:
        return uniform
    return _INTERPOLATION * count / row_total + (1.0 - _INTERPOLATION) * uniform


def render_sentence(sentence: Sequence[Token], template: Template = _TOKEN_TEMPLATE) -> str:
    """Render a tagged sentence as space-separated tokens, word/TAG by default."""
    return " ".join(template.substitute(word=word, tag=tag) for word, tag in sentence)


def tag_inventory(sentences: Iterable[Sequence[Token]]) -> str:
    """One line per tag with its token count, most frequent first, tags left-aligned."""
    counts = Counter(tag for sentence in sentences for _, tag in sentence)
    width = max((len(tag) for tag in counts), default=0)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return "\n".join(f"{tag:<{width}}  {n:>5}" for tag, n in ranked)


def transition_table(sentences: Sequence[Sequence[Token]], digits: int = 3) -> str:
    """
    Builds a plain-text table of smoothed tag transition probabilities from tagged sentences, as used by the HMM tagger. Transitions are counted between consecutive tags of each sentence, plus one transition from the sentence-start marker `<s>` to the sentence's first tag; nothing is counted after the last tag. Columns are the distinct tags in alphabetical order, and rows are `<s>` followed by the same tags. Each cell holds the probability of moving from the row's tag to the column's tag, estimated with the project's smoothed transition weighting, so that rows never observed still get a value. The first line is a header made of an empty cell followed by the column tags; each further line is the row label followed by its cells. Cells are separated by single tabs, probabilities are written in fixed-point notation with `digits` decimal places, and lines are joined by newlines without a trailing newline. If the sentences contain no tokens at all, an empty string is returned.

    Input-Output Arguments
    :param sentences: Sequence[Sequence[Token]]. Tagged sentences, each a sequence of (word, tag) pairs.
    :param digits: int, optional. Number of decimal places written for every probability. Defaults to 3.
    :return: str. The tab-separated transition table, or an empty string when there is no token.
    """
    tags = sorted({tag for sentence in sentences for _, tag in sentence})
    if not tags:
        return ""
    counts: Counter = Counter()
    for sentence in sentences:
        previous = "<s>"
        for _, tag in sentence:
            counts[previous, tag] += 1
            previous = tag
    lines = ["\t".join([""] + tags)]
    for row in ["<s>"] + tags:
        row_total = sum(counts[row, column] for column in tags)
        cells = [row]
        for column in tags:
            weight = transition_weight(counts[row, column], row_total, len(tags))
            cells.append(f"{weight:.{digits}f}")
        lines.append("\t".join(cells))
    return "\n".join(lines)


def most_likely_successor(sentences: Sequence[Sequence[Token]], tag: str) -> str:
    """Tag that most often follows the given tag, ties broken alphabetically; '' if none follows it."""
    followers: Counter = Counter()
    for sentence in sentences:
        for (_, left), (_, right) in zip(sentence, sentence[1:]):
            if left == tag:
                followers[right] += 1
    if not followers:
        return ""
    return min(followers, key=lambda t: (-followers[t], t))
