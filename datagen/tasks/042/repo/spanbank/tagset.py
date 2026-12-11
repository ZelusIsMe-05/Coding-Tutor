"""Tag sets: the labels a project annotates, plus the aliases left over from older guidelines."""

from typing import Dict, Iterable, Iterator, Mapping, Optional


class TagSet:
    """Canonical upper-case tags with aliases; a '.subtype' suffix folds into its parent tag."""

    def __init__(self, tags: Iterable[str], aliases: Optional[Mapping[str, str]] = None) -> None:
        self._tags = frozenset(tag.upper() for tag in tags)
        self._aliases: Dict[str, str] = {}
        for alias, tag in (aliases or {}).items():
            if tag.upper() not in self._tags:
                raise ValueError(f"alias {alias!r} points to unknown tag {tag!r}")
            self._aliases[alias.upper()] = tag.upper()

    def __contains__(self, tag: str) -> bool:
        return tag in self._tags

    def __iter__(self) -> Iterator[str]:
        return iter(sorted(self._tags))

    def __len__(self) -> int:
        return len(self._tags)

    def canonical(self, label: str) -> Optional[str]:
        """Map a raw label to its canonical tag, or None if it is outside the set.

        The label is upper-cased, any '.subtype' suffix is dropped, then aliases are resolved.
        """
        base = label.strip().upper().split(".", 1)[0]
        base = self._aliases.get(base, base)
        return base if base in self._tags else None
