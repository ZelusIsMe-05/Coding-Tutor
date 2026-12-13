"""Normalization of tagged DATE mentions into TIMEX3 values.

The tagger marks temporal expressions with span tags. This module turns the relative
ones ("yesterday", "in 3 days", "next week", "last Friday") into absolute values,
counted from the document creation time (DCT).
"""

import re
from collections import Counter
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from almanac.bilou import decode_spans, encode_spans
from almanac.timex import parse_timex_value, timex_value

WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_DCT_LINE = re.compile(r"^\s*DCT\s*[:=]\s*(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}):(\d{2}))?\s*$")


@dataclass(frozen=True)
class TimexMention:
    """A DATE mention: token span, surface text and TIMEX3 value (None when unresolved)."""

    start: int
    end: int
    text: str
    value: Optional[str]

    @property
    def resolved(self) -> bool:
        return self.value is not None


def parse_creation_time(header_lines: Iterable[str]) -> datetime:
    """Read the document creation time from a 'DCT: YYYY-MM-DD[THH:MM]' header line.

    A DCT without a time of day means midnight. Raises ValueError if no line matches.
    """
    for line in header_lines:
        match = _DCT_LINE.match(line)
        if match:
            day = date.fromisoformat(match.group(1))
            hour = int(match.group(2) or 0)
            minute = int(match.group(3) or 0)
            return datetime(day.year, day.month, day.day, hour, minute)
    raise ValueError("document header has no DCT line")


def weekday_before(anchor: date, weekday: str) -> date:
    """The latest date strictly before anchor that falls on the named weekday."""
    wanted = WEEKDAYS.index(weekday.lower())
    back = (anchor.weekday() - wanted) % 7 or 7
    return anchor - timedelta(days=back)


def weekday_after(anchor: date, weekday: str) -> date:
    """The earliest date strictly after anchor that falls on the named weekday."""
    wanted = WEEKDAYS.index(weekday.lower())
    ahead = (wanted - anchor.weekday()) % 7 or 7
    return anchor + timedelta(days=ahead)


def date_phrases(tokens: Sequence[str], tags: Sequence[str]) -> List[str]:
    """Surface text of every DATE span of a tagged sentence, in text order."""
    return [" ".join(tokens[start:end]) for label, start, end in decode_spans(tags) if label == "DATE"]


def resolve_dates(
    tokens: Sequence[str], tags: Sequence[str], anchor: datetime
) -> List[Tuple[int, int, Optional[str]]]:
    """
    Resolves the relative DATE expressions of one tagged sentence against the document creation time. The tags are the tagger's span tags; every DATE span is resolved, in text order, and spans with other labels are ignored. The supported forms are matched case-insensitively on the span's words: "today", "yesterday", "tomorrow"; "last week", "this week", "next week"; and "<N> <unit> ago" or "in <N> <unit>", where N is written in digits and the unit is hour, day or week (singular or plural). Offsets are applied to the full anchor time, so an hour offset can move the result to another day. Week expressions get a week value and all other expressions a day value, both in the project's TIMEX3 notation. A DATE span in any other form is kept with the value None. Different numbers of tokens and tags raise ValueError.

    Input-Output Arguments
    :param tokens: Sequence[str]. The words of the sentence.
    :param tags: Sequence[str]. One span tag per token, as produced by the tagger.
    :param anchor: datetime. The document creation time.
    :return: List[Tuple[int, int, Optional[str]]]. One (start, end, value) triple per DATE span, where end is an exclusive token index and value is the TIMEX3 value or None.
    """
    if len(tokens) != len(tags):
        raise ValueError(f"{len(tokens)} tokens but {len(tags)} tags")
    day_offsets = {"today": 0, "yesterday": -1, "tomorrow": 1}
    week_offsets = {"last week": -1, "this week": 0, "next week": 1}
    unit_steps = {"hour": timedelta(hours=1), "day": timedelta(days=1), "week": timedelta(weeks=1)}
    resolved: List[Tuple[int, int, Optional[str]]] = []
    for label, start, end in decode_spans(tags):
        if label != "DATE":
            continue
        words = [token.lower() for token in tokens[start:end]]
        phrase = " ".join(words)
        value: Optional[str] = None
        if phrase in day_offsets:
            value = timex_value((anchor + timedelta(days=day_offsets[phrase])).date(), "day")
        elif phrase in week_offsets:
            value = timex_value((anchor + timedelta(weeks=week_offsets[phrase])).date(), "week")
        elif len(words) == 3 and (words[2] == "ago" or words[0] == "in"):
            sign = -1 if words[2] == "ago" else 1
            amount, unit = (words[0], words[1]) if sign < 0 else (words[1], words[2])
            unit = unit[:-1] if unit.endswith("s") else unit
            if amount.isdigit() and unit in unit_steps:
                moment = anchor + sign * int(amount) * unit_steps[unit]
                value = timex_value(moment.date(), "week" if unit == "week" else "day")
        resolved.append((start, end, value))
    return resolved


def weekday_value(phrase: str, anchor: datetime) -> Optional[str]:
    """TIMEX3 day value of 'last <weekday>' or 'next <weekday>', or None for other phrases."""
    words = phrase.lower().split()
    if len(words) != 2 or words[1] not in WEEKDAYS:
        return None
    if words[0] == "last":
        return timex_value(weekday_before(anchor.date(), words[1]), "day")
    if words[0] == "next":
        return timex_value(weekday_after(anchor.date(), words[1]), "day")
    return None


def annotate(tokens: Sequence[str], tags: Sequence[str], anchor: datetime) -> List[TimexMention]:
    """Resolve the DATE spans of a sentence, falling back to weekday phrases, as TimexMention records."""
    mentions = []
    for start, end, value in resolve_dates(tokens, tags, anchor):
        text = " ".join(tokens[start:end])
        if value is None:
            value = weekday_value(text, anchor)
        mentions.append(TimexMention(start, end, text, value))
    return mentions


def render_inline(tokens: Sequence[str], mentions: Sequence[TimexMention]) -> str:
    """Sentence text with every resolved mention wrapped in a TIMEX3 element."""
    by_start = {mention.start: mention for mention in mentions}
    pieces: List[str] = []
    i = 0
    while i < len(tokens):
        mention = by_start.get(i)
        if mention is None:
            pieces.append(tokens[i])
            i += 1
            continue
        if mention.value is None:
            pieces.append(mention.text)
        else:
            pieces.append(f'<TIMEX3 type="DATE" value="{mention.value}">{mention.text}</TIMEX3>')
        i = mention.end
    return " ".join(pieces)


def granularity_counts(mentions: Iterable[TimexMention]) -> Dict[str, int]:
    """How many resolved mentions there are per granularity (day, week, ...)."""
    counts: Counter = Counter()
    for mention in mentions:
        if mention.value is not None:
            _, granularity = parse_timex_value(mention.value)
            counts[granularity] += 1
    return dict(counts)


def days_from_anchor(mention: TimexMention, anchor: datetime) -> Optional[int]:
    """Signed number of days between the anchor's date and the first day the mention covers."""
    if mention.value is None:
        return None
    first_day, _ = parse_timex_value(mention.value)
    return (first_day - anchor.date()).days


def keep_resolved_tags(tokens: Sequence[str], tags: Sequence[str], anchor: datetime) -> List[str]:
    """Span tags that keep only the DATE mentions that could be resolved."""
    spans = [("DATE", m.start, m.end) for m in annotate(tokens, tags, anchor) if m.resolved]
    return encode_spans(spans, len(tokens))
