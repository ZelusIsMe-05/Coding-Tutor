"""Offset conversions between Python string indices and the annotation editor.

The browser-based annotation editor addresses text in UTF-16 code units, so a
character outside the Basic Multilingual Plane (most emoji) takes two units
there but only one Python index. Every span that leaves lexmill goes through
these helpers.
"""


def _units(ch: str) -> int:
    """Number of UTF-16 code units needed for one character."""
    return 2 if ord(ch) > 0xFFFF else 1


def utf16_offset(text: str, index: int) -> int:
    """Convert a Python string index into text to the editor's UTF-16 code-unit offset."""
    if not 0 <= index <= len(text):
        raise IndexError(f"index {index} is outside the text")
    return index + sum(1 for ch in text[:index] if ord(ch) > 0xFFFF)


def utf16_length(text: str) -> int:
    """Length of text in UTF-16 code units."""
    return utf16_offset(text, len(text))


def char_index(text: str, offset: int) -> int:
    """Convert an editor UTF-16 offset back into a Python string index.

    Raises ValueError when the offset points into the middle of a surrogate pair.
    """
    units = 0
    for i, ch in enumerate(text):
        if units == offset:
            return i
        units += _units(ch)
        if units > offset:
            raise ValueError(f"offset {offset} splits a surrogate pair")
    if units == offset:
        return len(text)
    raise IndexError(f"offset {offset} is outside the text")
