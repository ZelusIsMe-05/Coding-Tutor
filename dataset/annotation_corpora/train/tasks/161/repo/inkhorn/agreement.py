"""Pairwise inter-annotator agreement over token-level tag layers.

Every comparison is made on cleaned tags, so two annotators who wrote the same
label with different chunk prefixes or spellings are counted as agreeing.
"""

from collections import Counter, deque
from dataclasses import dataclass
from typing import Deque, Dict, List, Sequence

from inkhorn.corpus import Layer
from inkhorn.errors import AlignmentError
from inkhorn.tagset import OUTSIDE, canonical_tag

PARTIAL_COST = 0.5
"""Cost of a token that both annotators mark as an entity, but with different types."""


@dataclass(frozen=True)
class Hotspot:
    """A run of tokens where two annotators disagree a lot; `stop` is exclusive."""

    start: int
    stop: int
    rate: float

    @property
    def size(self) -> int:
        return self.stop - self.start


def token_disagreement(first: str, second: str) -> float:
    """Disagreement cost of two cleaned tags at the same token.

    0.0 when they are equal, PARTIAL_COST when both are entities of different
    types, and 1.0 when only one of them marks an entity.
    """
    if first == second:
        return 0.0
    if first == OUTSIDE or second == OUTSIDE:
        return 1.0
    return PARTIAL_COST


def confusion_counts(first: Sequence[str], second: Sequence[str]) -> Counter:
    """Count the (tag_a, tag_b) pairs of cleaned tags over the aligned positions."""
    if len(first) != len(second):
        raise AlignmentError(f"cannot pair {len(first)} tags with {len(second)} tags")
    return Counter((canonical_tag(a), canonical_tag(b)) for a, b in zip(first, second))


def observed_agreement(first: Sequence[str], second: Sequence[str]) -> float:
    """Share of positions whose cleaned tags are identical (1.0 for empty layers)."""
    pairs = confusion_counts(first, second)
    total = sum(pairs.values())
    if total == 0:
        return 1.0
    return sum(n for (a, b), n in pairs.items() if a == b) / total


def cohen_kappa(first: Sequence[str], second: Sequence[str]) -> float:
    """Cohen's kappa on cleaned tags; 1.0 when chance agreement is already perfect."""
    pairs = confusion_counts(first, second)
    total = sum(pairs.values())
    if total == 0:
        return 1.0
    left: Counter = Counter()
    right: Counter = Counter()
    for (a, b), n in pairs.items():
        left[a] += n
        right[b] += n
    observed = sum(n for (a, b), n in pairs.items() if a == b) / total
    expected = sum(left[tag] * right[tag] for tag in left) / (total * total)
    if expected == 1.0:
        return 1.0
    return (observed - expected) / (1.0 - expected)


def weighted_disagreement(first: Sequence[str], second: Sequence[str]) -> float:
    """Mean per-token disagreement cost over two aligned layers (0.0 when empty)."""
    pairs = confusion_counts(first, second)
    total = sum(pairs.values())
    if total == 0:
        return 0.0
    return sum(token_disagreement(a, b) * n for (a, b), n in pairs.items()) / total


def disagreement_windows(
    first: Sequence[str],
    second: Sequence[str],
    width: int = 5,
    min_rate: float = 0.5,
) -> List[Hotspot]:
    """
    Slides a window of `width` consecutive tokens over two annotators' tags for the same text and reports every window whose average disagreement reaches `min_rate`. Tags are compared after the project's usual tag cleaning, and each token contributes the project's per-token disagreement cost, so a clash between two entity types does not weigh the same as an entity that only one annotator marked. Windows are reported in order of their first token, overlapping windows are all reported, and a text shorter than `width` yields no window at all. A width below 1 raises ValueError, and tag sequences of different lengths raise the project's alignment error.

    Input-Output Arguments
    :param first: Sequence[str]. Raw tags of the first annotator, one per token.
    :param second: Sequence[str]. Raw tags of the second annotator, aligned with `first`.
    :param width: int, optional. Number of tokens in each window. Defaults to 5.
    :param min_rate: float, optional. Smallest average disagreement that makes a window a hotspot. Defaults to 0.5.
    :return: List[Hotspot]. One hotspot per qualifying window, holding the index of its first token, the exclusive index after its last token and its average disagreement.
    """
    if width < 1:
        raise ValueError("width must be at least 1")
    if len(first) != len(second):
        raise AlignmentError(f"cannot pair {len(first)} tags with {len(second)} tags")
    window: Deque[float] = deque(maxlen=width)
    hotspots: List[Hotspot] = []
    for index, (tag_a, tag_b) in enumerate(zip(first, second)):
        window.append(token_disagreement(canonical_tag(tag_a), canonical_tag(tag_b)))
        if len(window) == width:
            rate = sum(window) / width
            if rate >= min_rate:
                hotspots.append(Hotspot(start=index - width + 1, stop=index + 1, rate=rate))
    return hotspots


def merge_hotspots(hotspots: Sequence[Hotspot]) -> List[Hotspot]:
    """Merge overlapping or touching hotspots; a merged hotspot keeps the highest rate."""
    merged: List[Hotspot] = []
    for spot in sorted(hotspots, key=lambda h: (h.start, h.stop)):
        if merged and spot.start <= merged[-1].stop:
            last = merged[-1]
            merged[-1] = Hotspot(last.start, max(last.stop, spot.stop), max(last.rate, spot.rate))
        else:
            merged.append(spot)
    return merged


def render_hotspot(words: Sequence[str], first: Sequence[str], second: Sequence[str],
                   spot: Hotspot) -> str:
    """Show a hotspot as 'word/tagA/tagB' items, starring the tokens that disagree."""
    items = []
    for i in range(spot.start, spot.stop):
        a, b = canonical_tag(first[i]), canonical_tag(second[i])
        mark = "" if a == b else "*"
        items.append(f"{mark}{words[i]}/{a}/{b}")
    return f"[{spot.start}:{spot.stop}] " + " ".join(items)


def compare_layers(first: Layer, second: Layer, width: int = 5,
                   min_rate: float = 0.5) -> Dict[str, object]:
    """Summarize the agreement between two annotators of the same document."""
    if first.doc_id != second.doc_id or first.words != second.words:
        raise AlignmentError(
            f"layers {first.doc_id!r} and {second.doc_id!r} do not cover the same words"
        )
    spots = merge_hotspots(disagreement_windows(first.tags, second.tags, width, min_rate))
    return {
        "doc_id": first.doc_id,
        "annotators": (first.annotator, second.annotator),
        "tokens": len(first),
        "agreement": observed_agreement(first.tags, second.tags),
        "kappa": cohen_kappa(first.tags, second.tags),
        "cost": weighted_disagreement(first.tags, second.tags),
        "hotspots": [render_hotspot(first.words, first.tags, second.tags, s) for s in spots],
    }
