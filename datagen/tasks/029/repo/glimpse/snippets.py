"""Query-biased snippets: pick the passages that best match a query and mark the hits."""

import heapq
import re
from dataclasses import dataclass
from typing import Dict, List

from glimpse.terms import normalize_term

_PASSAGE_BREAK = re.compile(r"(?<=[.!?;])\s+|\n+")


class UnknownStyle(LookupError):
    """Raised when a snippet style name or alias is not registered."""


@dataclass(frozen=True)
class SnippetStyle:
    """Markup put before and after a matched word, and between two passages of a snippet."""

    name: str
    before: str
    after: str
    separator: str


_STYLES: Dict[str, SnippetStyle] = {}
_ALIASES: Dict[str, str] = {}


def register_style(style: SnippetStyle, *aliases: str) -> None:
    """Register a style under its own name and any number of aliases (case-insensitive)."""
    key = style.name.lower()
    _STYLES[key] = style
    for alias in aliases:
        _ALIASES[alias.lower()] = key


def lookup_style(name: str) -> SnippetStyle:
    """Resolve a style name or alias, ignoring case and surrounding spaces.

    Returns the registered SnippetStyle (fields before, after, separator).
    Raises UnknownStyle for a name that is neither registered nor an alias.
    """
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    try:
        return _STYLES[key]
    except KeyError:
        raise UnknownStyle(name) from None


def available_styles() -> List[str]:
    """Names of the registered styles, sorted."""
    return sorted(_STYLES)


register_style(SnippetStyle("plain", "[", "]", " ... "), "text", "txt")
register_style(SnippetStyle("html", "<mark>", "</mark>", " &hellip; "), "htm", "web")
register_style(SnippetStyle("ansi", "\x1b[1m", "\x1b[22m", " ~ "), "terminal", "tty")


def split_passages(text: str) -> List[str]:
    """Split text into passages that end at '.', '!', '?' or ';' followed by whitespace, or at a line break.

    Passages are stripped and empty ones are dropped.
    """
    return [piece.strip() for piece in _PASSAGE_BREAK.split(text) if piece.strip()]


def build_snippet(text: str, query: str, max_passages: int = 2, style: str = "plain") -> str:
    """
    Builds a query-biased snippet for a search result. The document is cut into passages the way the rest of the project does it, and each passage is scored by how many distinct query terms it contains, with words compared after the project's term normalization. The best passages are kept, at most max_passages of them; among passages with the same score the earlier one wins. The kept passages are shown in their original document order, every word that matches a query term is wrapped in the markup of the requested style, and consecutive passages are joined with that style's separator. The style may be given by its name or one of its aliases, in any case; an unknown style raises UnknownStyle. A max_passages smaller than 1 raises ValueError. If no passage contains a query term, the result is the empty string.

    Input-Output Arguments
    :param text: str. The full text of the document.
    :param query: str. The user's query.
    :param max_passages: int, optional. The largest number of passages the snippet may contain. Defaults to 2.
    :param style: str, optional. Name or alias of the markup style. Defaults to "plain".
    :return: str. The snippet with highlighted matches, or "" when nothing matches.
    """
    if max_passages < 1:
        raise ValueError("max_passages must be at least 1")
    markup = lookup_style(style)
    wanted = {normalize_term(word) for word in re.findall(r"\w+", query)}
    passages = split_passages(text)
    scores: Dict[int, int] = {}
    for index, passage in enumerate(passages):
        found = {normalize_term(word) for word in re.findall(r"\w+", passage)} & wanted
        if found:
            scores[index] = len(found)
    if not scores:
        return ""
    best = heapq.nlargest(max_passages, scores, key=lambda index: (scores[index], -index))

    def mark(match: "re.Match[str]") -> str:
        word = match.group()
        if normalize_term(word) in wanted:
            return markup.before + word + markup.after
        return word

    pieces = [re.sub(r"\w+", mark, passages[index]) for index in sorted(best)]
    return markup.separator.join(pieces)


def strip_marks(snippet: str, style: str = "plain") -> str:
    """Remove a style's highlight markup from a snippet, keeping the separators."""
    markup = lookup_style(style)
    return snippet.replace(markup.before, "").replace(markup.after, "")


def marked_words(snippet: str, style: str = "plain") -> List[str]:
    """Return the highlighted words of a snippet, in order."""
    markup = lookup_style(style)
    pattern = re.escape(markup.before) + r"(.*?)" + re.escape(markup.after)
    return re.findall(pattern, snippet)
