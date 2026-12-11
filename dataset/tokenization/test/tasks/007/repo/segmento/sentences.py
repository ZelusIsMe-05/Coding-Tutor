"""Rule-based sentence splitting for raw English text."""

import re
from typing import Iterator, List, Tuple

from segmento.cleaning import clean_raw

# Words whose trailing period never ends a sentence, compared lower-cased with inner periods kept.
# "etc" is deliberately absent: in our corpora "etc." closes a sentence more often than not.
_ABBREVIATIONS = frozenset({
    "al", "approx", "cf", "dr", "e.g", "fig", "i.e", "jr", "mr", "mrs",
    "ms", "no", "pp", "prof", "st", "vol", "vs",
})


def ends_with_terminal(sentence: str) -> bool:
    """True if a sentence ends in ".", "!" or "?", ignoring closing quotes and brackets."""
    return sentence.rstrip("\"')]").endswith((".", "!", "?"))


def paragraphs(text: str) -> List[str]:
    """The cleaned paragraphs of a raw text, in order."""
    cleaned = clean_raw(text)
    return cleaned.split("\n\n") if cleaned else []


def split_sentences(text: str) -> List[str]:
    """
    Splits raw text into sentences. The text is first cleaned the same way as all raw input in the project, which also decides where paragraph breaks are and how the returned sentences are spelled. A sentence ends at a run of ".", "!" or "?" (possibly followed by closing quotes or brackets) that is followed by whitespace or by the end of the text, except when the next word starts with a lowercase letter, or when the run is a single period after one of the project's known abbreviations (the word before it is compared case-insensitively, ignoring opening quotes and brackets). A paragraph break always ends a sentence, even without punctuation. Text without visible content gives an empty list.

    Input-Output Arguments
    :param text: str. Raw text, possibly with line breaks, end-of-line hyphenation, typographic punctuation or invisible characters.
    :return: List[str]. The cleaned sentences in order, without surrounding whitespace.
    """
    def take(rest: str) -> List[str]:
        rest = rest.strip()
        if not rest:
            return []
        limit = rest.find("\n\n")
        if limit < 0:
            limit = len(rest)
        for match in re.finditer(r"[.!?]+[\"')\]]*", rest[:limit]):
            end = match.end()
            if end < limit and not rest[end].isspace():
                continue
            if rest[end:limit].lstrip()[:1].islower():
                continue
            words = rest[:match.start()].split()
            word = words[-1].lstrip("\"'([").lower() if words else ""
            if match.group() == "." and word in _ABBREVIATIONS:
                continue
            return [rest[:end]] + take(rest[end:])
        return [rest[:limit].strip()] + take(rest[limit:])

    return take(clean_raw(text))


def sentence_count(text: str) -> int:
    """Number of sentences in a raw text."""
    return len(split_sentences(text))


def by_paragraph(text: str) -> List[List[str]]:
    """Sentences grouped by the paragraph they belong to."""
    return [split_sentences(paragraph) for paragraph in paragraphs(text)]


def first_sentence(text: str, max_chars: int = 0) -> str:
    """The first sentence of a text; if longer than max_chars (0 = no limit), cut at a space and end with "..."."""
    sentences = split_sentences(text)
    if not sentences:
        return ""
    first = sentences[0]
    if max_chars and len(first) > max_chars:
        return first[:max_chars].rsplit(" ", 1)[0] + "..."
    return first


def unterminated(text: str) -> List[str]:
    """Sentences without terminal punctuation, such as headings or truncated lines."""
    return [sentence for sentence in split_sentences(text) if not ends_with_terminal(sentence)]


def iter_windows(text: str, size: int = 2) -> Iterator[Tuple[str, ...]]:
    """Yield every run of `size` consecutive sentences, for context-aware models."""
    if size < 1:
        raise ValueError("size must be positive")
    sentences = split_sentences(text)
    for i in range(len(sentences) - size + 1):
        yield tuple(sentences[i:i + size])
