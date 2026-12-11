"""Co-occurrence cells and their JSON-friendly packing.

Counts are persisted as JSON objects, which only allow string keys, so every
(context, target) cell is packed into a single string.
"""

import json
from typing import Dict, Iterable, Mapping, Optional, Sequence, Set, Tuple

_SEPARATOR = "\t"


def cell_key(context: str, target: str) -> str:
    """Pack a (context, target) cell into one string key; words may not contain tabs."""
    if not context or not target:
        raise ValueError("both words of a cell must be non-empty")
    if _SEPARATOR in context or _SEPARATOR in target:
        raise ValueError("words of a cell may not contain a tab")
    return f"{context}{_SEPARATOR}{target}"


def split_cell(key: str) -> Tuple[str, str]:
    """Unpack a key built by cell_key into its (context, target) pair, context word first."""
    context, separator, target = key.partition(_SEPARATOR)
    if not separator or not context or not target:
        raise ValueError(f"not a packed cell key: {key!r}")
    return context, target


def count_cells(
    sentences: Iterable[Sequence[str]],
    window: int = 2,
    contexts: Optional[Set[str]] = None,
) -> Dict[str, int]:
    """Count how often a context word occurs within `window` tokens of each target word.

    Keys are packed with cell_key; when `contexts` is given, only those words count as contexts.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    counts: Dict[str, int] = {}
    for tokens in sentences:
        for i, target in enumerate(tokens):
            lo, hi = max(0, i - window), min(len(tokens), i + window + 1)
            for j in range(lo, hi):
                context = tokens[j]
                if j == i or (contexts is not None and context not in contexts):
                    continue
                key = cell_key(context, target)
                counts[key] = counts.get(key, 0) + 1
    return counts


def dumps_counts(counts: Mapping[str, int]) -> str:
    """Serialize packed counts as a JSON object with sorted keys."""
    return json.dumps(dict(counts), sort_keys=True)


def loads_counts(text: str) -> Dict[str, int]:
    """Parse counts written by dumps_counts, rejecting malformed keys and negative counts."""
    raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError("counts must be a JSON object")
    counts: Dict[str, int] = {}
    for key, value in raw.items():
        split_cell(key)
        if not isinstance(value, int) or value < 0:
            raise ValueError(f"bad count for {key!r}: {value!r}")
        counts[key] = value
    return counts
