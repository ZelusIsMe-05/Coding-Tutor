"""Input and configuration checks shared by every morsel entry point."""

import re
import unicodedata

MAX_CHARS = 2000

_ALLOWED_CONTROLS = "\t\n\r"


class LexError(ValueError):
    """Rejected input or configuration; ``code`` names the reason (M1xx input, M2xx rules)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def check_input(text: object) -> None:
    """Raise LexError unless text is a str (else code M101) of at most MAX_CHARS characters
    (else M102) that has no control character other than tab, newline or carriage return
    (else M103, with the character as U+XXXX and its offset in the message)."""
    if not isinstance(text, str):
        raise LexError("M101", f"expected str, got {type(text).__name__}")
    if len(text) > MAX_CHARS:
        raise LexError("M102", f"input has {len(text)} characters, the limit is {MAX_CHARS}")
    for offset, ch in enumerate(text):
        if ch not in _ALLOWED_CONTROLS and unicodedata.category(ch) == "Cc":
            raise LexError("M103", f"control character U+{ord(ch):04X} at offset {offset}")


def check_rule(kind: str, pattern: str) -> None:
    """Raise LexError for a rule name that is not an identifier (M201) or a pattern
    that does not compile or can match the empty string (M202)."""
    if not kind.isidentifier():
        raise LexError("M201", f"invalid rule name {kind!r}")
    try:
        compiled = re.compile(pattern)
    except re.error as exc:
        raise LexError("M202", f"rule {kind!r} has an invalid pattern: {exc}") from None
    if compiled.match("") is not None:
        raise LexError("M202", f"rule {kind!r} can match the empty string")
