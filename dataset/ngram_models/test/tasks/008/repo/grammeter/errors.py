"""Error type shared by every grammeter component."""


class NgramError(ValueError):
    """Invalid input for an n-gram model.

    `code` is a stable identifier ("NG-xxx") that callers and log parsers match on;
    the message reads "<code>: <details>".
    """

    def __init__(self, code: str, details: str) -> None:
        super().__init__(f"{code}: {details}")
        self.code = code
