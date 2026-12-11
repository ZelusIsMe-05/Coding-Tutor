"""A bounded memo for pairwise distances."""

from collections import OrderedDict
from typing import List, Optional, Tuple


class DistanceMemo:
    """Least-recently-used memo of distances keyed by packed string pairs.

    The public counters `hits` and `misses` record how many fetches found or
    missed a stored distance.
    """

    def __init__(self, capacity: int = 4096) -> None:
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.hits = 0
        self.misses = 0
        self._entries: "OrderedDict[bytes, float]" = OrderedDict()

    def fetch(self, key: bytes) -> Optional[float]:
        """Return the distance stored under a packed pair key, or None if there is none.

        Every call counts as one hit or one miss; a hit also marks the entry as recently used.
        """
        if key in self._entries:
            self.hits += 1
            self._entries.move_to_end(key)
            return self._entries[key]
        self.misses += 1
        return None

    def keep(self, key: bytes, distance: float) -> None:
        """Store a distance under a packed pair key, evicting the least recently used entry when full."""
        if not isinstance(key, bytes):
            raise TypeError("memo keys must be packed bytes")
        self._entries[key] = float(distance)
        self._entries.move_to_end(key)
        while len(self._entries) > self.capacity:
            self._entries.popitem(last=False)

    def __len__(self) -> int:
        return len(self._entries)

    def items(self) -> List[Tuple[bytes, float]]:
        """All stored (key, distance) pairs, least recently used first."""
        return list(self._entries.items())

    def hit_rate(self) -> float:
        """Fraction of fetches that were hits, 0.0 before any fetch."""
        total = self.hits + self.misses
        return self.hits / total if total else 0.0
