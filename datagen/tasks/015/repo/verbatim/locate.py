"""Locate quotations inside longer documents, tolerating OCR noise, case and accents."""

import re
from collections import deque
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

from verbatim.ocr import soft_equal
from verbatim.text import word_spans
from verbatim.weights import token_weight


@dataclass(frozen=True)
class Hit:
    """A located passage: character offsets into the document and how well it matched (0 to 1)."""

    start: int
    end: int
    score: float

    def excerpt(self, document: str) -> str:
        """The matched passage as it appears in the document."""
        return document[self.start:self.end]

    def overlaps(self, other: "Hit") -> bool:
        """Whether the two passages share at least one character."""
        return self.start < other.end and other.start < self.end


def exact_positions(quote: str, document: str) -> List[int]:
    """Start offsets of every case-insensitive, verbatim occurrence of the quotation."""
    if not quote:
        return []
    return [m.start() for m in re.finditer(re.escape(quote), document, re.IGNORECASE)]


def find_quote(quote: str, document: str, threshold: float = 0.8) -> Optional[Hit]:
    """
    Finds the passage of a document that best matches a quotation while tolerating small differences such as case, accents and OCR misreadings. The quotation and the document are split into words the same way as everywhere else in the project, and every run of consecutive document words as long as the quotation is compared with it position by position. A passage's score is the share of the quotation's evidence it reproduces, where each word counts according to how much it reveals about a match, so a differing function word costs less than a differing content word or number. The best-scoring passage wins, the earliest one on ties, and it is returned only if its score reaches the threshold. Returns None when no passage qualifies or the document has fewer words than the quotation. ValueError is raised when the threshold is not in (0, 1] or the quotation contains no words.

    Input-Output Arguments
    :param quote: str. The quotation to look for.
    :param document: str. The text to search.
    :param threshold: float, optional. The smallest score a passage needs, greater than 0 and at most 1. Defaults to 0.8.
    :return: Optional[Hit]. The best passage, given as character offsets into the document and its score, or None.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in (0, 1]")
    query = [span.text for span in word_spans(quote)]
    if not query:
        raise ValueError("the quotation contains no words")
    weights = [token_weight(word) for word in query]
    total = sum(weights)
    window = deque(maxlen=len(query))
    best = None
    for span in word_spans(document):
        window.append(span)
        if len(window) < len(query):
            continue
        matched = sum(w for word, w, seen in zip(query, weights, window) if soft_equal(word, seen.text))
        score = matched / total
        if score >= threshold and (best is None or score > best.score):
            best = Hit(window[0].start, window[-1].end, score)
    return best


def find_quotes(quotes: Iterable[str], document: str, threshold: float = 0.8) -> Dict[str, Optional[Hit]]:
    """Locate several quotations in the same document."""
    return {quote: find_quote(quote, document, threshold) for quote in quotes}


def merge_hits(hits: Iterable[Hit]) -> List[Hit]:
    """Merge overlapping hits into one passage that keeps the higher score, sorted by start offset."""
    merged: List[Hit] = []
    for hit in sorted(hits, key=lambda h: (h.start, h.end)):
        if merged and merged[-1].overlaps(hit):
            last = merged[-1]
            merged[-1] = Hit(last.start, max(last.end, hit.end), max(last.score, hit.score))
        else:
            merged.append(hit)
    return merged


def highlight(document: str, hits: Iterable[Hit], left: str = "[[", right: str = "]]") -> str:
    """Return the document with every (merged) hit wrapped in the given markers."""
    pieces, cursor = [], 0
    for hit in merge_hits(hits):
        pieces.extend([document[cursor:hit.start], left, hit.excerpt(document), right])
        cursor = hit.end
    pieces.append(document[cursor:])
    return "".join(pieces)
