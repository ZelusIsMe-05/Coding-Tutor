"""Conversions between the offset units used by exported annotation files.

The export tool counts positions in UTF-8 bytes of the document, while Python
strings are indexed by characters. The two only agree on ASCII text.
"""


def byte_to_char(text: str, offset: int) -> int:
    """Convert a UTF-8 byte offset into `text` to a character offset.

    Raises ValueError if the offset is negative, past the end of the encoded
    text, or falls inside a multi-byte character.
    """
    encoded = text.encode("utf-8")
    if not 0 <= offset <= len(encoded):
        raise ValueError(f"byte offset {offset} is outside 0..{len(encoded)}")
    try:
        return len(encoded[:offset].decode("utf-8"))
    except UnicodeDecodeError:
        raise ValueError(f"byte offset {offset} splits a character") from None


def char_to_byte(text: str, offset: int) -> int:
    """Convert a character offset into `text` to the matching UTF-8 byte offset."""
    if not 0 <= offset <= len(text):
        raise ValueError(f"character offset {offset} is outside 0..{len(text)}")
    return len(text[:offset].encode("utf-8"))
