"""Plain-text reports about a part-of-speech tagged corpus."""

from collections import Counter
from string import Template
from typing import Iterable, List, Optional, Sequence, Tuple

from tagtally.tagset import UPOS, is_known, is_open_class, tag_order

Sentence = Sequence[Tuple[str, str]]

# One row of a tag table: tag, token count, share of all tokens.
_ROW = "{tag:<6}{count:>7}{share:>8.1%}"
_SUMMARY = Template("$name: $tokens tokens in $sentences sentences, $tags distinct tags")


def lexical_density(sentences: Iterable[Sentence]) -> float:
    """Share of tokens that carry an open-class (content word) tag; 0.0 for an empty corpus."""
    tags = [tag for sentence in sentences for _word, tag in sentence]
    if not tags:
        return 0.0
    return sum(is_open_class(tag) for tag in tags) / len(tags)


def summarize(name: str, sentences: Sequence[Sentence]) -> str:
    """One-line description such as 'dev: 12 tokens in 2 sentences, 5 distinct tags'."""
    tags = [tag for sentence in sentences for _word, tag in sentence]
    return _SUMMARY.substitute(name=name, tokens=len(tags), sentences=len(sentences),
                               tags=len(set(tags)))


def tag_frequency_table(sentences: Iterable[Sequence[Tuple[str, str]]], top: Optional[int] = None) -> str:
    """
    Builds the tag frequency table of a part-of-speech tagged corpus as plain text, one row per tag, using the fixed-width row layout shared by the project's reports: the tag, the number of tokens that carry it, and its share of all tokens of the corpus as a percentage. Rows go from the most to the least frequent tag, and tags with the same count follow the canonical order of the project's tag set. When top is given only the first top rows are kept, but shares stay relative to all tokens of the corpus. Rows are separated by newlines with no trailing newline, and a corpus without tokens gives an empty string. Raises ValueError if top is smaller than 1.

    Input-Output Arguments
    :param sentences: Iterable[Sequence[Tuple[str, str]]]. The corpus, as sentences of (word, tag) pairs.
    :param top: Optional[int], optional. The number of rows to keep; None keeps a row for every tag. Defaults to None.
    :return: str. The formatted table.
    """
    if top is not None and top < 1:
        raise ValueError("top must be at least 1")
    counts = Counter(tag for sentence in sentences for _word, tag in sentence)
    total = sum(counts.values())
    if total == 0:
        return ""
    ranked = sorted(counts.items(), key=lambda item: (-item[1], tag_order(item[0])))
    if top is not None:
        ranked = ranked[:top]
    rows = [_ROW.format(tag=tag, count=count, share=count / total) for tag, count in ranked]
    return "\n".join(rows)


def unseen_tags(sentences: Iterable[Sentence]) -> List[str]:
    """Universal POS tags that never occur in the corpus, in tag set order."""
    seen = {tag for sentence in sentences for _word, tag in sentence}
    return [tag for tag in UPOS if tag not in seen]


def foreign_tags(sentences: Iterable[Sentence]) -> List[str]:
    """Tags used in the corpus that are not Universal POS tags, sorted alphabetically."""
    return sorted({tag for sentence in sentences for _word, tag in sentence if not is_known(tag)})
