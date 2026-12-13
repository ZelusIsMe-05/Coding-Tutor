"""Readable explanations of how words relate in the PPMI vector space.

``contour explain`` prints these blocks and the documentation snapshots are
compared against them character for character, so every layout lives in one of
the templates below.
"""

import math
from string import Template
from typing import Iterable, List, Tuple

from contour.cooc import CooccurrenceTable, UnknownWordError
from contour.weighting import ppmi_vector

# Header of a single-word summary.
WORD_HEADER = Template("$word: $count weighted contexts")
# One context line of a single-word summary.
WORD_ROW = "  {context:<12}{weight:>7.3f}"
# First line of a pair explanation; ``score`` is inserted as ready-made text.
PAIR_HEADER = Template("$left ~ $right  (cosine $score)")
# One shared-context line of a pair explanation.
CONTEXT_ROW = "  {rank}. {context:<10}{left:>6.2f}{right:>6.2f}"


def strongest_contexts(
    table: CooccurrenceTable, word: str, limit: int = 5
) -> List[Tuple[str, float]]:
    """A word's contexts with the highest PPMI weight, strongest first, ties alphabetical."""
    weights = ppmi_vector(table, word)
    ranked = sorted(weights.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:limit]


def describe_word(table: CooccurrenceTable, word: str, limit: int = 5) -> str:
    """Multi-line summary of a word: how many contexts carry weight, then the strongest ones."""
    if word not in table:
        raise UnknownWordError(word)
    lines = [WORD_HEADER.substitute(word=word, count=len(ppmi_vector(table, word)))]
    for context, weight in strongest_contexts(table, word, limit):
        lines.append(WORD_ROW.format(context=context, weight=weight))
    return "\n".join(lines)


def explain_pair(table: CooccurrenceTable, left: str, right: str, limit: int = 3) -> str:
    """
    Explains how similar two words are in the package's weighted vector space, as the text block printed by the explain command. Both words must have counts in the table; otherwise the package's error for unknown words is raised for the first missing word, left before right. Each word becomes its sparse vector weighted the way the package weights co-occurrence counts. The first line, built from the pair header template, names both words and gives their cosine similarity written with three decimals (0.000 when a vector is empty). It is followed by one line per shared context, built from the shared-context row template with a rank starting at 1, the context, and its weight for the left and for the right word. Shared contexts are those that carry weight for both words, ordered by the product of the two weights (largest first, ties alphabetical), at most limit of them. Lines are joined with newlines, without a trailing newline.

    Input-Output Arguments
    :param table: CooccurrenceTable. The co-occurrence counts of the corpus.
    :param left: str. The first word of the pair.
    :param right: str. The second word of the pair.
    :param limit: int, optional. Maximum number of shared contexts to list. Defaults to 3.
    :return: str. The explanation block.
    """
    for word in (left, right):
        if word not in table:
            raise UnknownWordError(word)
    u = ppmi_vector(table, left)
    v = ppmi_vector(table, right)
    shared = sorted(u.keys() & v.keys(), key=lambda c: (-(u[c] * v[c]), c))
    dot = sum(u[c] * v[c] for c in shared)
    norms = math.sqrt(sum(w * w for w in u.values())) * math.sqrt(sum(w * w for w in v.values()))
    score = dot / norms if norms else 0.0
    lines = [PAIR_HEADER.substitute(left=left, right=right, score=f"{score:.3f}")]
    for rank, context in enumerate(shared[:limit], start=1):
        lines.append(CONTEXT_ROW.format(rank=rank, context=context, left=u[context], right=v[context]))
    return "\n".join(lines)


def explain_against(
    table: CooccurrenceTable, word: str, others: Iterable[str], limit: int = 3
) -> str:
    """Explanations of ``word`` against each of ``others``, separated by blank lines."""
    return "\n\n".join(explain_pair(table, word, other, limit) for other in others)


def context_overlap(table: CooccurrenceTable, left: str, right: str) -> float:
    """Jaccard overlap of the two words' weighted context sets; 0.0 when both are empty."""
    a = set(ppmi_vector(table, left))
    b = set(ppmi_vector(table, right))
    union = a | b
    return len(a & b) / len(union) if union else 0.0
