"""OCR-aware comparison of words taken from scanned sources."""

# Character sequences that OCR engines commonly read in place of each other.
_CONFUSIONS = (("m", "rn"), ("w", "vv"), ("0", "o"), ("1", "l"))


def ocr_key(word: str) -> str:
    """Comparison key of a folded word in which commonly confused characters are made identical.

    'm' and 'rn', 'w' and 'vv', '0' and 'o', '1' and 'l' get the same key, so 'rnodern'
    and 'modern' share a key.
    """
    for source, target in _CONFUSIONS:
        word = word.replace(source, target)
    return word


def soft_equal(a: str, b: str) -> bool:
    """Whether two folded words are the same word, allowing for OCR confusions."""
    return a == b or ocr_key(a) == ocr_key(b)
