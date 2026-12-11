"""Anchor character-offset annotations to token positions."""

from bisect import bisect_left
from typing import Iterable, List, NamedTuple, Optional, Sequence, Tuple

from stratum.errors import MisalignedSpan
from stratum.tagsets import Tag, get_tagset

# Annotation tools often grab a neighbouring space; boundaries this close to a token edge are accepted.
SNAP_TOLERANCE = 1


class TokenSpan(NamedTuple):
    """An annotation over tokens start..stop-1 carrying its resolved tag."""

    start: int
    stop: int
    tag: Tag

    @property
    def width(self) -> int:
        return self.stop - self.start


def snap_to_edge(edges: Sequence[int], offset: int) -> Optional[int]:
    """Index of the sorted edge closest to offset if it is at most SNAP_TOLERANCE characters
    away, preferring the earlier edge on a tie; None when no edge is close enough."""
    pos = bisect_left(edges, offset)
    best = None
    for idx in (pos - 1, pos):
        if 0 <= idx < len(edges):
            gap = abs(edges[idx] - offset)
            if gap <= SNAP_TOLERANCE and (best is None or gap < abs(edges[best] - offset)):
                best = idx
    return best


def anchor_spans(token_offsets: Sequence[Tuple[int, int]],
                 annotations: Iterable[Tuple[int, int, str]], scheme: str) -> List[TokenSpan]:
    """
    Converts standoff annotations given as character offsets into spans over token positions. The tag set is looked up by its registered name, and every label code is resolved through that tag set, so codes are matched regardless of case and legacy aliases map to their canonical tag. A character boundary that misses a token edge by no more than the project's snapping tolerance is moved onto that edge; a boundary that cannot be snapped, or a span that ends up covering no token, raises the project's span-alignment error. Unknown tag-set names and unknown labels raise the errors of the tag-set registry. The result is ordered by start token, then by stop token.

    Input-Output Arguments
    :param token_offsets: Sequence[Tuple[int, int]]. (start, end) character offsets of the tokens, end exclusive, in text order.
    :param annotations: Iterable[Tuple[int, int, str]]. (begin, end, label code) triples with end exclusive, in any order.
    :param scheme: str. Name of the tag set the label codes belong to.
    :return: List[TokenSpan]. One span per annotation; stop is exclusive and tag is the resolved Tag.
    """
    tagset = get_tagset(scheme)
    starts = [start for start, _ in token_offsets]
    ends = [end for _, end in token_offsets]
    spans = []
    for begin, end, code in annotations:
        first = snap_to_edge(starts, begin)
        last = snap_to_edge(ends, end)
        if first is None or last is None or last < first:
            raise MisalignedSpan(begin, end)
        spans.append(TokenSpan(first, last + 1, tagset.resolve(code)))
    spans.sort(key=lambda span: (span.start, span.stop))
    return spans


def covered_text(text: str, token_offsets: Sequence[Tuple[int, int]], span: TokenSpan) -> str:
    """Original text covered by a token span, from its first token's start to its last token's end."""
    return text[token_offsets[span.start][0]:token_offsets[span.stop - 1][1]]
