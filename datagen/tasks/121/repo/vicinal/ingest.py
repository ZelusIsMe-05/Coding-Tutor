"""Feed raw text into co-occurrence tables.

Lines are the unit of context: a window never reaches from one line into the next,
so documents are laid out one sentence per line before they are absorbed.
"""

import re
from collections import Counter
from typing import Iterable, List, Sequence

from vicinal.scrub import WORD_RE, scrub_token
from vicinal.space import CooccurrenceTable
from vicinal.windows import decay_weight

_BLANK_LINES = re.compile(r"\n\s*\n+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(]?[A-Z0-9])")


def split_paragraphs(text: str) -> List[str]:
    """Split a document on blank lines, dropping paragraphs that are only whitespace."""
    return [part.strip() for part in _BLANK_LINES.split(text) if part.strip()]


def split_sentences(paragraph: str) -> List[str]:
    """Split a paragraph after ., ! or ? when the next word starts with a capital or digit."""
    flat = " ".join(paragraph.split())
    return [part for part in _SENTENCE_END.split(flat) if part]


def document_lines(text: str) -> List[str]:
    """Lay a document out one sentence per line, paragraph by paragraph."""
    lines: List[str] = []
    for paragraph in split_paragraphs(text):
        lines.extend(split_sentences(paragraph))
    return lines


def absorb_lines(table: CooccurrenceTable, lines: Iterable[str], window: int = 2) -> int:
    """
    Adds the co-occurrences found in a batch of raw text lines to a table. Each line is cut into raw tokens and cleaned with the project's token rules; tokens the cleaner discards are removed before windows are formed, so the words on either side of them become neighbours. Windows never cross from one line into the next, and blank lines contribute nothing. Every pair of kept tokens at most `window` positions apart is recorded once, symmetrically, with the project's distance-decayed weight for that window.

    Input-Output Arguments
    :param table: CooccurrenceTable. The table that receives the weights; it is updated in place.
    :param lines: Iterable[str]. Raw text, one context region per line. May be any iterable, including a generator.
    :param window: int, optional. The largest distance, in kept tokens, between two co-occurring words. Must be at least 1, otherwise ValueError is raised. Defaults to 2.
    :return: int. The number of kept tokens processed over all lines.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    kept = 0
    for line in lines:
        tokens = [token for token in map(scrub_token, WORD_RE.findall(line)) if token]
        kept += len(tokens)
        for i, word in enumerate(tokens):
            for offset in range(1, window + 1):
                if i + offset >= len(tokens):
                    break
                table.bump(word, tokens[i + offset], decay_weight(offset, window))
    return kept


def absorb_document(table: CooccurrenceTable, text: str, window: int = 2) -> int:
    """Absorb a whole document, using one sentence per context line."""
    return absorb_lines(table, document_lines(text), window)


def token_frequencies(lines: Iterable[str]) -> Counter:
    """Count kept tokens across lines, cleaned the same way absorbed lines are."""
    counts: Counter = Counter()
    for line in lines:
        counts.update(token for token in map(scrub_token, WORD_RE.findall(line)) if token)
    return counts


def build_table(documents: Sequence[str], window: int = 2, min_count: int = 1) -> CooccurrenceTable:
    """Build a table from documents, then prune words seen fewer than `min_count` times."""
    table = CooccurrenceTable()
    frequencies: Counter = Counter()
    for document in documents:
        lines = document_lines(document)
        absorb_lines(table, lines, window)
        frequencies.update(token_frequencies(lines))
    if min_count > 1:
        table.prune(word for word, count in frequencies.items() if count < min_count)
    return table
