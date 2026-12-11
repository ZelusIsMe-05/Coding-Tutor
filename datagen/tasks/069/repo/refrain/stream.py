"""Drop near-duplicate lines from a stream by comparing each one with the recent ones."""

import re
from collections import Counter, deque
from typing import Deque, Iterable, Iterator, List

# Lines at least this similar to a recent line count as repeats. Tuned on alert
# logs where only ids, counters and a trailing word change between repeats.
ECHO_THRESHOLD = 0.78

_DIGITS = re.compile(r"\d+")
_SPACES = re.compile(r"\s+")


def _shape(line: str) -> str:
    """Lower-case the line, delete digits and collapse whitespace."""
    return _SPACES.sub(" ", _DIGITS.sub("", line.lower())).strip()


def _bigrams(text: str) -> Counter:
    """Multiset of adjacent character pairs."""
    return Counter(text[i:i + 2] for i in range(len(text) - 1))


class EchoFilter:
    """Remembers the last few admitted lines and turns away lines that echo one of them."""

    def __init__(self, window: int = 8) -> None:
        if window < 1:
            raise ValueError("window must be at least 1")
        self._recent: Deque[str] = deque(maxlen=window)

    def similarity(self, a: str, b: str) -> float:
        """Dice coefficient of the character-bigram multisets of two lines after lower-casing,
        deleting digits and collapsing whitespace; 1.0 when neither has a bigram."""
        x, y = _bigrams(_shape(a)), _bigrams(_shape(b))
        total = sum(x.values()) + sum(y.values())
        if total == 0:
            return 1.0
        return 2 * sum((x & y).values()) / total

    def admit(self, line: str) -> bool:
        """
        Decides whether a line from the stream is new enough to keep. The line is compared with each of the most recently admitted lines, as many as the filter's window holds, using the filter's own similarity measure. If it is at least as similar to any of them as the project's repeat threshold, it is turned away and not remembered. Otherwise it is remembered as the newest admitted line, which pushes the oldest one out once the window is full, so a line whose earlier copy has left the window is admitted again. Lines are remembered exactly as given.

        Input-Output Arguments
        :param self: EchoFilter. The filter that holds the recently admitted lines.
        :param line: str. The incoming line.
        :return: bool. True if the line was admitted, False if it echoes a recent line.
        """
        for previous in self._recent:
            if self.similarity(line, previous) >= ECHO_THRESHOLD:
                return False
        self._recent.append(line)
        return True

    def filter(self, lines: Iterable[str]) -> Iterator[str]:
        """Yield the admitted lines, in stream order."""
        return (line for line in lines if self.admit(line))

    def recent(self) -> List[str]:
        """The remembered lines, oldest first."""
        return list(self._recent)

    def clear(self) -> None:
        """Forget every remembered line."""
        self._recent.clear()
