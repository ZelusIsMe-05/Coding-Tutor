"""Clean raw extracted text (PDF dumps, OCR output, web pages) before segmentation."""

import re
import unicodedata

# Soft hyphen and zero-width characters that PDF and web extractors leave behind.
_INVISIBLE = dict.fromkeys(map(ord, "­​‌‍⁠﻿"))
_TYPOGRAPHY = str.maketrans({
    "‘": "'", "’": "'", "“": '"', "”": '"',
    "–": "-", "—": "-", " ": " ", "\t": " ",
})
# A word broken by a hyphen at the end of a line: "tok-\nenizer", "Jean-\nPaul".
_BROKEN_WORD_RE = re.compile(r"([^\W\d_])- *\n *([^\W\d_])")
# Two or more line breaks, possibly with spaces between them, separate paragraphs.
_PARAGRAPH_RE = re.compile(r"\n *(?:\n *)+")
_SPACES_RE = re.compile(r" {2,}")
_TAG_RE = re.compile(r"<[^<>]+>")


def _mend(match: "re.Match[str]") -> str:
    """Re-join a word split across lines; keep the hyphen when the second part starts with a capital."""
    left, right = match.group(1), match.group(2)
    return left + right if right.islower() else f"{left}-{right}"


def clean_raw(text: str) -> str:
    """Normalize raw text for segmentation.

    Unifies line endings, drops soft hyphens and zero-width characters, straightens curly quotes,
    turns en/em dashes into "-" and the ellipsis character into "...", re-joins words hyphenated
    across a line break (the hyphen is kept only before a capital letter), keeps every run of
    blank lines as one paragraph break (two newlines), turns other line breaks into spaces and
    squeezes runs of spaces.
    """
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = text.translate(_INVISIBLE).translate(_TYPOGRAPHY).replace("…", "...")
    text = _BROKEN_WORD_RE.sub(_mend, text)
    parts = (_SPACES_RE.sub(" ", part.replace("\n", " ")).strip() for part in _PARAGRAPH_RE.split(text))
    return "\n\n".join(part for part in parts if part)


def strip_markup(text: str) -> str:
    """Replace HTML-like tags with spaces, then clean the result with clean_raw."""
    return clean_raw(_TAG_RE.sub(" ", text))
