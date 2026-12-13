"""Exceptions raised by dragnet."""


class DragnetError(Exception):
    """Base class for dragnet errors."""


class DuplicateDocument(DragnetError):
    """Raised when a document id is added to an index that already holds it."""

    def __init__(self, doc_id: str) -> None:
        super().__init__(f"document {doc_id!r} is already indexed")
        self.doc_id = doc_id
