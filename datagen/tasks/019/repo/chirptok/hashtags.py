"""Hashtag detection and segmentation for the post tokenizer."""

import re
from enum import Enum
from typing import Dict, List, Mapping, NamedTuple

from chirptok.scoring import piece_score

# A hashtag is a '#' that is not preceded by a word character, followed by word characters
# that include at least one letter: '#2024' and the '#club' in 'run#club' are not hashtags.
HASHTAG_RE = re.compile(r"(?<!\w)#(\w*[^\W\d_]\w*)")

# Boundaries the author typed on purpose: an acronym before a capitalized word, a
# capitalized or lower-case word, an all-caps run, or a digit run. Underscores never match.
_CHUNK_RE = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


class SegmentKind(Enum):
    """What a piece of a segmented hashtag is."""

    WORD = "word"
    NUMBER = "number"
    UNKNOWN = "unknown"


class Segment(NamedTuple):
    """One piece of a segmented hashtag."""

    text: str
    kind: SegmentKind


def is_hashtag(token: str) -> bool:
    """True if a whole token is a hashtag by the tokenizer's rules."""
    return HASHTAG_RE.fullmatch(token) is not None


def _camel_chunks(body: str) -> List[str]:
    """Split a hashtag body at case changes, digit runs and underscores, lower-casing the chunks:
    'NYCMarathon2024' -> ['nyc', 'marathon', '2024'], 'i_love_it' -> ['i', 'love', 'it']."""
    return [chunk.lower() for chunk in _CHUNK_RE.findall(body)]


def expand_hashtags(post: str, counts: Mapping[str, int]) -> Dict[str, List[Segment]]:
    """
    Finds the hashtags of a post and splits each one into words. Only what the tokenizer recognizes as a hashtag is considered, and each distinct hashtag is expanded once, keyed by its text including '#', in order of first appearance. The body is first cut where its author marked boundaries (letter case, digits, underscores); each lower-cased letter chunk is then segmented into the sequence of pieces with the best total score under the project's segmentation scoring, given the lexicon counts. Digit chunks become number segments; a letter piece is a word segment when the lexicon gives it a positive count and an unknown segment otherwise. A post without hashtags gives an empty dict.

    Input-Output Arguments
    :param post: str. The raw text of the post.
    :param counts: Mapping[str, int]. Lexicon word counts, keyed by lower-case word.
    :return: Dict[str, List[Segment]]. The segments of every hashtag, keyed by the hashtag as written.
    """
    expanded: Dict[str, List[Segment]] = {}
    for match in HASHTAG_RE.finditer(post):
        tag = match.group(0)
        if tag in expanded:
            continue
        segments: List[Segment] = []
        for chunk in _camel_chunks(match.group(1)):
            if chunk.isdigit():
                segments.append(Segment(chunk, SegmentKind.NUMBER))
                continue
            n = len(chunk)
            best = [0.0] + [float("-inf")] * n
            back = [0] * (n + 1)
            for end in range(1, n + 1):
                for start in range(end):
                    score = best[start] + piece_score(chunk[start:end], counts)
                    if score > best[end]:
                        best[end], back[end] = score, start
            pieces: List[str] = []
            end = n
            while end > 0:
                pieces.append(chunk[back[end]:end])
                end = back[end]
            for piece in reversed(pieces):
                known = counts.get(piece, 0) > 0
                segments.append(Segment(piece, SegmentKind.WORD if known else SegmentKind.UNKNOWN))
        expanded[tag] = segments
    return expanded


def hashtag_words(post: str, counts: Mapping[str, int]) -> List[str]:
    """All segment texts of a post's hashtags, in order, ready to append to its token list."""
    return [seg.text for segments in expand_hashtags(post, counts).values() for seg in segments]


def strip_hashtags(post: str) -> str:
    """Remove hashtags from a post and collapse the whitespace they leave behind."""
    return " ".join(HASHTAG_RE.sub(" ", post).split())


def unknown_ratio(segments: List[Segment]) -> float:
    """Share of letter segments the lexicon does not know; 0.0 when there are none."""
    letters = [seg for seg in segments if seg.kind is not SegmentKind.NUMBER]
    if not letters:
        return 0.0
    return sum(seg.kind is SegmentKind.UNKNOWN for seg in letters) / len(letters)
