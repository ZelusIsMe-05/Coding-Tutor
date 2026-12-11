"""Exceptions raised by scorebook."""


class SegmentMismatch(ValueError):
    """System outputs and references do not line up segment by segment."""
