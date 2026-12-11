"""Registry of relative date expressions ("tomorrow", "next week") and their aliases."""

from datetime import timedelta
from typing import Dict, Iterable, List, Optional

_ONE_DAY = timedelta(days=1)


class AnchorRegistry:
    """Resolves relative date expressions, and their chat-style aliases, to day offsets."""

    def __init__(self) -> None:
        self._offsets: Dict[str, timedelta] = {}
        self._aliases: Dict[str, str] = {}

    def register(self, name: str, offset: timedelta, aliases: Iterable[str] = ()) -> None:
        """Add an expression with its offset from the reference day; each alias points to it."""
        if offset % _ONE_DAY:
            raise ValueError("anchor offsets must be a whole number of days")
        self._offsets[name] = offset
        for alias in aliases:
            self._aliases[alias] = name

    def resolve(self, key: str) -> Optional[timedelta]:
        """Return the offset of a folded expression or alias (one word, or two joined by a space).

        Returns None when the key is not a known expression.
        """
        return self._offsets.get(self._aliases.get(key, key))

    def names(self) -> List[str]:
        """Canonical expression names, sorted."""
        return sorted(self._offsets)

    def __len__(self) -> int:
        return len(self._offsets)


def default_registry() -> AnchorRegistry:
    """Registry with the English expressions recognized out of the box."""
    registry = AnchorRegistry()
    registry.register("today", timedelta(0), aliases=("2day", "tdy"))
    registry.register("tomorrow", timedelta(days=1), aliases=("tmrw", "tmr", "2moro"))
    registry.register("yesterday", timedelta(days=-1), aliases=("yday", "yest"))
    registry.register("overmorrow", timedelta(days=2))
    # British English: "tomorrow week" is a week from tomorrow.
    registry.register("tomorrow week", timedelta(days=8))
    registry.register("next week", timedelta(weeks=1), aliases=("nxt week", "next wk", "nxt wk"))
    registry.register("last week", timedelta(weeks=-1), aliases=("last wk",))
    registry.register("fortnight", timedelta(weeks=2))
    return registry
