"""Label space helpers shared by the sluice classifiers and scorecards."""

from typing import Dict, Iterable, List, Tuple

OUT_OF_SPACE = "<oos>"


def build_label_space(labels: Iterable[str]) -> Tuple[List[str], Dict[str, int]]:
    """Sort the distinct labels and append the out-of-space name as the last entry.

    Returns (ordered, index): `ordered` includes the out-of-space name at the end,
    `index` maps only the real labels to their positions.
    """
    distinct = sorted({label.strip() for label in labels if label.strip()})
    if not distinct:
        raise ValueError("a label space needs at least one label")
    if OUT_OF_SPACE in distinct:
        raise ValueError(f"{OUT_OF_SPACE!r} is reserved for out-of-space predictions")
    ordered = distinct + [OUT_OF_SPACE]
    return ordered, {label: i for i, label in enumerate(distinct)}


def encode_labels(labels: Iterable[str], index: Dict[str, int]) -> List[int]:
    """Encode labels as positions; labels outside the index map to the out-of-space position."""
    fallback = len(index)
    return [index.get(label, fallback) for label in labels]


def decode_labels(codes: Iterable[int], ordered: List[str]) -> List[str]:
    """Turn positions produced by encode_labels back into label names."""
    return [ordered[code] for code in codes]
