"""Prefix-based tagging schemes (BIO, BIOES, BILOU, IO) and the registry that resolves them by name."""

from typing import Dict, FrozenSet, List, NamedTuple, Optional, Sequence


class Span(NamedTuple):
    """A labelled token span; end is exclusive."""

    label: str
    start: int
    end: int


class UnknownSchemeError(LookupError):
    """Raised when a tagging scheme name or alias is not registered."""


class TagScheme:
    """A tagging scheme defined by the prefixes that begin, continue, end or form a single-token span."""

    def __init__(self, name: str, begin: Optional[str] = "B", inside: str = "I",
                 last: Optional[str] = None, unit: Optional[str] = None, outside: str = "O") -> None:
        self.name = name
        self.begin, self.inside, self.last, self.unit = begin, inside, last, unit
        self.outside = outside
        self._prefixes: FrozenSet[str] = frozenset(p for p in (begin, inside, last, unit) if p)
        self._continuing: FrozenSet[str] = frozenset(p for p in (inside, last) if p)
        self._closing: FrozenSet[str] = frozenset(p for p in (last, unit) if p)

    def decode(self, tags: Sequence[str]) -> List[Span]:
        """Turn tags such as 'B-PER' into Span(label, start, end) tuples in order, end exclusive.

        A tag that cannot continue the open span (other label, or a beginning prefix) opens a new
        span, so slightly malformed sequences still decode. Unknown prefixes raise ValueError.
        """
        spans: List[Span] = []
        open_label: Optional[str] = None
        start = 0
        for i, tag in enumerate(tags):
            prefix, _, label = tag.partition("-")
            if open_label is not None and not (label == open_label and prefix in self._continuing):
                spans.append(Span(open_label, start, i))
                open_label = None
            if tag == self.outside:
                continue
            if prefix not in self._prefixes or not label:
                raise ValueError(f"tag {tag!r} is not valid in the {self.name} scheme")
            if open_label is None:
                open_label, start = label, i
            if prefix in self._closing:
                spans.append(Span(open_label, start, i + 1))
                open_label = None
        if open_label is not None:
            spans.append(Span(open_label, start, len(tags)))
        return spans

    def encode(self, spans: Sequence[Span], length: int) -> List[str]:
        """Write non-overlapping spans back as a tag sequence of the given length."""
        tags = [self.outside] * length
        for label, start, end in spans:
            if end - start == 1 and self.unit:
                tags[start] = f"{self.unit}-{label}"
                continue
            for i in range(start, end):
                tags[i] = f"{self.inside}-{label}"
            if self.begin:
                tags[start] = f"{self.begin}-{label}"
            if self.last:
                tags[end - 1] = f"{self.last}-{label}"
        return tags


_SCHEMES: Dict[str, TagScheme] = {}
_ALIASES: Dict[str, str] = {}


def register_scheme(scheme: TagScheme, *aliases: str) -> None:
    """Make a scheme resolvable by its name and by any aliases, ignoring letter case."""
    key = scheme.name.lower()
    _SCHEMES[key] = scheme
    for alias in aliases:
        _ALIASES[alias.lower()] = key


def resolve_scheme(name: str) -> TagScheme:
    """Return the registered scheme for a name or alias, ignoring case and surrounding spaces.

    Raises UnknownSchemeError for names that are not registered.
    """
    key = name.strip().lower()
    key = _ALIASES.get(key, key)
    try:
        return _SCHEMES[key]
    except KeyError:
        raise UnknownSchemeError(name) from None


def scheme_names() -> List[str]:
    """Return the canonical names of all registered schemes, sorted."""
    return sorted(_SCHEMES)


register_scheme(TagScheme("bio"), "iob2")
register_scheme(TagScheme("bioes", last="E", unit="S"), "iobes")
register_scheme(TagScheme("bilou", last="L", unit="U"))
register_scheme(TagScheme("io", begin=None))
