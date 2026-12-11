"""Hierarchical segment annotations read from the corpus label files.

A segment is a dict with a "tier" name (such as "utterance", "word" or "phone"),
a "label", "start" and "end" times exactly as stored in the label files, and an
optional list of "children" segments of a lower tier, kept in time order.
"""

import json
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from tierline.units import htk_to_ms, htk_to_seconds, ms_to_htk

Segment = Dict[str, Any]
Interval = Tuple[str, int, int]

REQUIRED_KEYS = ("tier", "label", "start", "end")


def load_segment(raw: str) -> Segment:
    """Parse one serialized segment tree and check that every node has the required keys."""
    root = json.loads(raw)
    pending = [root]
    while pending:
        node = pending.pop()
        missing = [key for key in REQUIRED_KEYS if key not in node]
        if missing:
            raise ValueError(f"segment is missing {', '.join(missing)}")
        pending.extend(node.get("children", []))
    return root


def make_segment(tier: str, label: str, start_ms: int, end_ms: int,
                 children: Optional[Iterable[Segment]] = None) -> Segment:
    """Build a segment from millisecond times, storing them in label-file units."""
    node: Segment = {"tier": tier, "label": label, "start": ms_to_htk(start_ms), "end": ms_to_htk(end_ms)}
    if children:
        node["children"] = list(children)
    return node


def collect_tier(node: Segment, tier: str, min_ms: int = 0) -> List[Interval]:
    """
    Collects the segments of one tier from a segment tree. The given segment and its descendants are searched in pre-order, children in their stored order, and a segment that belongs to the requested tier is reported without looking inside it. Each result is a (label, start, end) tuple whose times are whole milliseconds converted from the units the label files store. Segments whose converted duration is shorter than min_ms are left out. The result is empty when no segment has the tier. ValueError is raised when min_ms is negative, when a segment ends before it starts, or when a child segment is not contained in its parent.

    Input-Output Arguments
    :param node: Dict[str, Any]. The root segment, with "tier", "label", "start", "end" and optional "children" keys.
    :param tier: str. The name of the tier to collect, such as "word" or "phone".
    :param min_ms: int, optional. The shortest duration, in milliseconds, that a collected segment may have. Defaults to 0.
    :return: List[Tuple[str, int, int]]. One (label, start_ms, end_ms) tuple per collected segment, in time order.
    """
    if min_ms < 0:
        raise ValueError("min_ms must not be negative")
    if node["end"] < node["start"]:
        raise ValueError(f"segment {node['label']!r} ends before it starts")
    if node["tier"] == tier:
        start, end = htk_to_ms(node["start"]), htk_to_ms(node["end"])
        if end - start < min_ms:
            return []
        return [(node["label"], start, end)]
    found = []
    for child in node.get("children", []):
        if child["start"] < node["start"] or child["end"] > node["end"]:
            raise ValueError(f"segment {child['label']!r} lies outside {node['label']!r}")
        found.extend(collect_tier(child, tier, min_ms))
    return found


def tier_names(node: Segment) -> Set[str]:
    """Every tier name used in the tree, the root's included."""
    names = {node["tier"]}
    for child in node.get("children", []):
        names |= tier_names(child)
    return names


def duration_seconds(node: Segment) -> float:
    """Length of a segment in seconds."""
    return htk_to_seconds(node["end"] - node["start"])
