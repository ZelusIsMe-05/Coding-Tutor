"""Review order for adjudication: which disagreements a curator sees first."""

from typing import Mapping

# Label clashes are quick to settle and affect the most downstream counts, so
# they go first; spans that only one annotator marked need a closer read.
KIND_RANK = {"clash": 0, "missing": 1}


def review_key(dispute: Mapping) -> tuple:
    """Sort key for dispute records: kind rank, then start offset, then longer spans first."""
    return (KIND_RANK[dispute["kind"]], dispute["start"], dispute["start"] - dispute["end"])


def is_blocking(dispute: Mapping) -> bool:
    """Whether a dispute must be settled before the document can be released."""
    return dispute["kind"] == "clash"
