"""Exceptions raised by vectura."""


class VecturaError(Exception):
    """Configuration or input error; ``code`` is a stable identifier callers can match on."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail
