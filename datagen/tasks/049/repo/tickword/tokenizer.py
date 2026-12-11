"""Chat-text tokenizer that turns relative date expressions into day tokens."""

import re
from datetime import date, datetime
from typing import List, Optional

from tickword.anchors import AnchorRegistry, default_registry
from tickword.textnorm import fold_token, is_wordlike

# URLs stay whole, words keep inner apostrophes (don't, o'clock),
# and runs of punctuation (?!, ...) form a single token.
_TOKEN_RE = re.compile(r"https?://\S+|\w+(?:'\w+)*|[^\w\s]+")
_DAY_PREFIX = "<date:"


def day_token(day: date) -> str:
    """Render a calendar day as the special token the tokenizer emits: ``<date:YYYY-MM-DD>``."""
    return f"{_DAY_PREFIX}{day.isoformat()}>"


def parse_day_token(token: str) -> Optional[date]:
    """Return the day encoded by a day token, or None if the token is not one."""
    if not (token.startswith(_DAY_PREFIX) and token.endswith(">")):
        return None
    return date.fromisoformat(token[len(_DAY_PREFIX):-1])


class StampTokenizer:
    """Splits chat text into folded tokens and replaces relative dates with day tokens."""

    def __init__(self, registry: Optional[AnchorRegistry] = None) -> None:
        self._registry = registry if registry is not None else default_registry()

    def stamp(self, text: str, today: date) -> List[str]:
        """
        Tokenizes a piece of chat text and replaces every relative date expression in it (such as "tomorrow" or one of its informal spellings) by a single day token for the day it refers to. The text is split into tokens the way the rest of the tokenizer splits text, and every token is normalized the same way as the rest of the package before it is looked up among the expressions this tokenizer knows. An expression may span one or two consecutive tokens; when a two-token expression starts at a position it takes precedence over a one-token expression at the same position. An expression whose offset is zero days still counts as resolved. Days are computed relative to `today`; if `today` is a datetime, only its calendar day is used. Tokens that are not part of an expression are kept, in their normalized form and original order.

        Input-Output Arguments
        :param self: StampTokenizer. An instance of the StampTokenizer class that holds the registry of known relative date expressions.
        :param text: str. Raw chat or note text.
        :param today: date. The day the text was written. A datetime is also accepted.
        :return: List[str]. The normalized tokens in order, each date expression replaced by one day token.
        """
        if isinstance(today, datetime):
            today = today.date()
        tokens = [fold_token(raw) for raw in _TOKEN_RE.findall(text)]
        out: List[str] = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens):
                offset = self._registry.resolve(f"{tokens[i]} {tokens[i + 1]}")
                if offset is not None:
                    out.append(day_token(today + offset))
                    i += 2
                    continue
            offset = self._registry.resolve(tokens[i])
            out.append(tokens[i] if offset is None else day_token(today + offset))
            i += 1
        return out

    def words(self, text: str, today: date) -> List[str]:
        """Like stamp(), but drops tokens made only of punctuation."""
        return [tok for tok in self.stamp(text, today) if is_wordlike(tok)]

    def mentioned_days(self, text: str, today: date) -> List[date]:
        """Distinct days referred to in the text, earliest first."""
        days = {parse_day_token(tok) for tok in self.stamp(text, today)}
        days.discard(None)
        return sorted(days)
