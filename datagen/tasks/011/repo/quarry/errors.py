"""Exceptions raised while reading and running search queries."""


class QueryError(Exception):
    """Base class for every query problem that is reported back to the user."""


class QuerySyntaxError(QueryError):
    """The query text cannot be tokenized; `offset` is the character position of the problem."""

    def __init__(self, message: str, offset: int) -> None:
        super().__init__(f"{message} (at offset {offset})")
        self.message = message
        self.offset = offset

    def pointer(self, text: str) -> str:
        """Two lines for error messages: the query and a caret under the offending character."""
        return f"{text}\n{' ' * self.offset}^"


class EmptyQuery(QueryError):
    """The query has no clause that could match a document."""
