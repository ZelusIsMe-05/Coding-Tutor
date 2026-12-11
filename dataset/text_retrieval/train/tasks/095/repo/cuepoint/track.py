"""Subtitle tracks that can be searched for the moments where words are spoken."""

import re
from dataclasses import dataclass
from functools import cached_property, lru_cache, wraps
from typing import Callable, Dict, List, Optional, TypeVar

_FRAME_RATE = 25  # MicroDVD cue times are frame numbers of the PAL master
_CUE_LINE = re.compile(r"^\{(\d+)\}\{(\d+)\}(.*)$")
_STYLE_CODE = re.compile(r"\{[^}]*\}")
_WORD = re.compile(r"[\w']+")

Method = TypeVar("Method", bound=Callable[..., object])


@lru_cache(maxsize=4096)
def frames_to_clock(frame: int) -> str:
    """Format a frame number as the player's seek label: "M:SS", or "H:MM:SS" from one hour on.

    Partial seconds are dropped, so a label never points past the start of its cue.
    """
    seconds = frame // _FRAME_RATE
    hours, rest = divmod(seconds, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _invalidates_index(method: Method) -> Method:
    """Decorator for SubtitleTrack methods that change the cues: drops the cached word index."""

    @wraps(method)
    def wrapper(self, *args, **kwargs):
        self.__dict__.pop("_word_index", None)
        return method(self, *args, **kwargs)

    return wrapper  # type: ignore[return-value]


@dataclass(frozen=True)
class Cue:
    """One subtitle: its first and last frame, and its text with line breaks turned into spaces."""

    start: int
    end: int
    text: str

    @property
    def words(self) -> List[str]:
        """Lower-cased words of the subtitle; apostrophes stay inside words."""
        return _WORD.findall(self.text.lower())


class SubtitleTrack:
    """The subtitles of one recording, searchable by the words spoken in them."""

    def __init__(self) -> None:
        self._cues: List[Cue] = []

    @classmethod
    def from_microdvd(cls, source: str) -> "SubtitleTrack":
        """Read a MicroDVD file: one "{start}{end}text" line per cue, "|" between screen lines."""
        track = cls()
        for line_no, line in enumerate(source.splitlines(), start=1):
            if not line.strip():
                continue
            match = _CUE_LINE.match(line.strip())
            if match is None:
                raise ValueError(f"line {line_no}: not a MicroDVD cue")
            start, end, text = match.groups()
            text = _STYLE_CODE.sub("", text).replace("|", " ").strip()
            track.add_cue(Cue(int(start), int(end), text))
        return track

    @_invalidates_index
    def add_cue(self, cue: Cue) -> None:
        """Add a subtitle; cues are kept in time order."""
        if cue.end < cue.start:
            raise ValueError("a cue cannot end before it starts")
        self._cues.append(cue)
        self._cues.sort(key=lambda c: (c.start, c.end))

    @_invalidates_index
    def shift(self, frames: int) -> None:
        """Move every cue by a number of frames, e.g. to resync the track after an edit."""
        self._cues = [Cue(c.start + frames, c.end + frames, c.text) for c in self._cues]

    @cached_property
    def _word_index(self) -> Dict[str, Dict[int, int]]:
        """Inverted index built on first use: word -> {cue start frame: occurrences in that cue}."""
        index: Dict[str, Dict[int, int]] = {}
        for cue in self._cues:
            for word in cue.words:
                postings = index.setdefault(word, {})
                postings[cue.start] = postings.get(cue.start, 0) + 1
        return index

    def __len__(self) -> int:
        return len(self._cues)

    def jump_points(self, query: str, limit: int = 5) -> List[str]:
        """
        Lists the moments where the query is spoken, for the player's "jump to" menu. The query is lower-cased and split on whitespace, and a repeated word counts once. Only subtitles that contain every query word qualify; they are ranked by the total number of occurrences of the query words in the subtitle, most first, and the earlier subtitle wins a tie. Each result is the subtitle's start time written as the seek label the player displays. An empty query, or a query with a word that is never spoken, gives an empty list. Subtitles added or moved after an earlier search are taken into account.

        Input-Output Arguments
        :param self: SubtitleTrack. The subtitle track, holding the cues and the word index built from them.
        :param query: str. The words to look for.
        :param limit: int, optional. The maximum number of results. Must be at least 1, otherwise ValueError is raised. Defaults to 5.
        :return: List[str]. The seek labels of the matching subtitles, best first.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1")
        words = list(dict.fromkeys(query.lower().split()))
        if not words:
            return []
        postings = [self._word_index.get(word) for word in words]
        if any(posting is None for posting in postings):
            return []
        starts = set(postings[0])
        for posting in postings[1:]:
            starts &= posting.keys()
        ranked = sorted(starts, key=lambda start: (-sum(posting[start] for posting in postings), start))
        return [frames_to_clock(start) for start in ranked[:limit]]

    def cue_at(self, frame: int) -> Optional[Cue]:
        """The subtitle on screen at the given frame, or None."""
        for cue in self._cues:
            if cue.start <= frame <= cue.end:
                return cue
        return None

    def vocabulary(self) -> List[str]:
        """Every distinct spoken word, alphabetically."""
        return sorted(self._word_index)

    def transcript(self) -> str:
        """All subtitle text in time order, one cue per line."""
        return "\n".join(cue.text for cue in self._cues)
