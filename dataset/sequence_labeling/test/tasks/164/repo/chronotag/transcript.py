"""BIO-tagged speech transcripts whose tokens carry their times."""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable, List, Optional, Sequence, Tuple

from chronotag.timecode import format_timecode

# A stored token is the tuple (start_ms, end_ms, tag, text); both offsets are
# milliseconds from the moment the recording started.
TimedToken = Tuple[int, int, str, str]

_CLITICS = frozenset({"'s", "'re", "'ll", "'ve", "'d", "'m", "n't"})


def split_tag(tag: str) -> Tuple[str, str]:
    """
    Split a BIO tag into (entity_type, boundary), e.g. "B-ORG" -> ("ORG", "B").

    The outside tag "O" gives ("", "O"); any other shape raises ValueError.
    """
    if tag == "O":
        return "", "O"
    boundary, sep, entity = tag.partition("-")
    if not sep or boundary not in ("B", "I") or not entity:
        raise ValueError(f"malformed BIO tag: {tag!r}")
    return entity, boundary


def join_tokens(words: Sequence[str]) -> str:
    """Join spoken tokens with spaces, gluing clitics such as "'s" or "n't" to the token before them."""
    text = ""
    for word in words:
        if text and word.lower() in _CLITICS:
            text += word
        else:
            text = f"{text} {word}" if text else word
    return text


@dataclass(frozen=True)
class Mention:
    """
    An entity mention placed on the wall clock.

    Fields, in order: kind (the entity type, e.g. "PER"), text (the mention's
    tokens joined for display), start (when its first token starts) and end
    (when its last token ends), both datetimes.
    """

    kind: str
    text: str
    start: datetime
    end: datetime

    @property
    def duration(self) -> timedelta:
        return self.end - self.start


class TimedTranscript:
    """The tagged tokens of one recording, kept in time order."""

    def __init__(self, started_at: datetime, max_pause: timedelta = timedelta(milliseconds=750)) -> None:
        if max_pause < timedelta(0):
            raise ValueError("max_pause must not be negative")
        self._started_at = started_at
        self._max_pause = max_pause
        self._tokens: List[TimedToken] = []

    @classmethod
    def from_rows(
        cls,
        started_at: datetime,
        rows: Iterable[Tuple[str, str, int, int]],
        max_pause: timedelta = timedelta(milliseconds=750),
    ) -> "TimedTranscript":
        """Build a transcript from (text, tag, start_ms, end_ms) rows given in time order."""
        transcript = cls(started_at, max_pause)
        for text, tag, start_ms, end_ms in rows:
            transcript.add(text, tag, start_ms, end_ms)
        return transcript

    def add(self, text: str, tag: str, start_ms: int, end_ms: int) -> None:
        """Append one token; it must not start before the previous token ends."""
        split_tag(tag)
        if end_ms < start_ms:
            raise ValueError("a token cannot end before it starts")
        if self._tokens and start_ms < self._tokens[-1][1]:
            raise ValueError("tokens must be added in time order without overlap")
        self._tokens.append((start_ms, end_ms, tag, text))

    def __len__(self) -> int:
        return len(self._tokens)

    def timed_mentions(self, kind: Optional[str] = None) -> List[Mention]:
        """
        Collects the entity mentions of the transcript and places them on the wall clock. Tokens are read in time order. A B tag always opens a new mention. An I tag continues the open mention only when it has the same entity type and the silence between the previous token's end and its own start is not longer than the transcript's allowed pause; otherwise it opens a new mention. An O tag closes the open mention. The text of a mention is its tokens joined the way the package displays spoken text, its start is the recording's start time plus the first token's start offset, and its end is the recording's start time plus the last token's end offset. An empty transcript gives an empty list.

        Input-Output Arguments
        :param self: TimedTranscript. The transcript that holds the recording's start time, the allowed pause and the tagged tokens.
        :param kind: str, optional. When given, only mentions of this entity type are returned. Defaults to None, which keeps every type.
        :return: List[Mention]. The mentions in the order they start.
        """
        spans: List[list] = []
        open_entity = None
        previous_end = 0
        for start_ms, end_ms, tag, text in self._tokens:
            entity, boundary = split_tag(tag)
            pause = timedelta(milliseconds=start_ms - previous_end)
            if boundary == "O":
                open_entity = None
            elif boundary == "I" and entity == open_entity and pause <= self._max_pause:
                spans[-1][1].append(text)
                spans[-1][3] = end_ms
            else:
                spans.append([entity, [text], start_ms, end_ms])
                open_entity = entity
            previous_end = end_ms
        return [
            Mention(
                entity,
                join_tokens(words),
                self._started_at + timedelta(milliseconds=first_ms),
                self._started_at + timedelta(milliseconds=last_ms),
            )
            for entity, words, first_ms, last_ms in spans
            if kind is None or entity == kind
        ]

    def speaking_time(self) -> timedelta:
        """Total time covered by tokens, leaving out the pauses between them."""
        return sum((timedelta(milliseconds=end - start) for start, end, _, _ in self._tokens), timedelta(0))

    def tokens_between(self, start: datetime, end: datetime) -> List[str]:
        """Texts of the tokens whose start falls inside the wall-clock interval [start, end)."""
        lo = (start - self._started_at) // timedelta(milliseconds=1)
        hi = (end - self._started_at) // timedelta(milliseconds=1)
        return [text for start_ms, _, _, text in self._tokens if lo <= start_ms < hi]

    def subtitle_lines(self) -> List[str]:
        """One "HH:MM:SS,mmm --> HH:MM:SS,mmm  TEXT" line per token, for quick inspection."""
        return [
            f"{format_timecode(timedelta(milliseconds=s))} --> {format_timecode(timedelta(milliseconds=e))}  {text}"
            for s, e, _, text in self._tokens
        ]
