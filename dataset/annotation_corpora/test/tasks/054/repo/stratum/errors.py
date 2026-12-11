"""Exceptions raised while reading and aligning annotations."""


class AnnotationError(Exception):
    """Base class for every stratum annotation problem."""


class UnknownTagSet(AnnotationError, LookupError):
    """No tag set is registered under the requested name."""


class UnknownLabel(AnnotationError, LookupError):
    """A label code is neither a tag nor an alias of the tag set in use."""


class MisalignedSpan(AnnotationError):
    """A character span cannot be lined up with token boundaries."""

    def __init__(self, begin: int, end: int) -> None:
        super().__init__(f"span {begin}-{end} does not line up with token boundaries")
        self.begin = begin
        self.end = end
