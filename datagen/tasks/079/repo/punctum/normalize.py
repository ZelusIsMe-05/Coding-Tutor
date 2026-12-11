"""Character-level normalization shared by the tokenizer and its consumers."""

import re
import unicodedata

# Typographic quotes and apostrophes mapped one-to-one onto ASCII, so folding
# never changes the length of a string and character offsets stay valid.
_QUOTE_TABLE = str.maketrans({
    "‘": "'",  # left single quotation mark
    "’": "'",  # right single quotation mark, also the typographic apostrophe
    "ʼ": "'",  # modifier letter apostrophe
    "“": '"',
    "”": '"',
    "«": '"',
    "»": '"',
})

_SPACE_RUN = re.compile(r"\s+")

# Lower-cased abbreviations after which a full stop does not end a sentence.
ABBREVIATIONS = frozenset({"dr", "mr", "mrs", "ms", "prof", "st", "vs", "etc", "approx", "fig"})


def fold_quotes(text: str) -> str:
    """Replace typographic quotes and apostrophes by ASCII ones; the length is unchanged."""
    return text.translate(_QUOTE_TABLE)


def canonical_form(text: str) -> str:
    """Lookup key for a token: NFKC-normalized, quotes folded to ASCII, then case-folded.

    Case folding is stronger than lower-casing, e.g. 'Straße' becomes 'strasse'.
    """
    return unicodedata.normalize("NFKC", fold_quotes(text)).casefold()


def collapse_spaces(text: str) -> str:
    """Replace every run of whitespace by a single space and trim both ends."""
    return _SPACE_RUN.sub(" ", text).strip()
