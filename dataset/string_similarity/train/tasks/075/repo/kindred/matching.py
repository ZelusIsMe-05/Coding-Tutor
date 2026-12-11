"""Reconcile free-text names (form entries, OCR output, imports) against a canonical list."""

import re
from collections import Counter
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from kindred.errors import KindredError
from kindred.validation import require_fraction, require_positive_int

_PAD = "#"
_TOKEN_RE = re.compile(r"[a-z0-9]+")


class AmbiguousMatch(KindredError):
    """Raised when a name is equally close to several canonical entries."""

    code = "E_AMBIGUOUS"

    def __init__(self, name: str, candidates: Sequence[str]) -> None:
        self.name = name
        self.candidates: Tuple[str, ...] = tuple(candidates)
        super().__init__(f"{name!r} matches {len(self.candidates)} entries equally well")


def name_key(text: str) -> str:
    """Lower-case a name, keep its alphanumeric tokens and sort them, so word order is ignored."""
    return " ".join(sorted(_TOKEN_RE.findall(text.lower())))


def char_bigrams(text: str) -> Counter:
    """Multiset of character bigrams of the name key, padded with '#' at both ends."""
    key = name_key(text)
    if not key:
        return Counter()
    padded = f"{_PAD}{key}{_PAD}"
    return Counter(padded[i:i + 2] for i in range(len(padded) - 1))


def dice_similarity(a: str, b: str) -> float:
    """Dice coefficient of the padded bigram multisets of two names (1.0 means same key)."""
    first, second = char_bigrams(a), char_bigrams(b)
    total = sum(first.values()) + sum(second.values())
    if total == 0:
        return 0.0
    shared = sum((first & second).values())
    return 2.0 * shared / total


def shared_bigrams(a: str, b: str) -> List[str]:
    """Bigrams two names have in common, sorted, for explaining a match to a reviewer."""
    common = char_bigrams(a) & char_bigrams(b)
    return sorted(common.elements())


def reconcile(names: Iterable[str], canonical: Sequence[str], cutoff: float = 0.75) -> Dict[str, Optional[str]]:
    """
    Maps every free-text name to the canonical entry it most likely refers to. Each name is scored against every canonical entry with the project's name similarity, which ignores case, punctuation and word order. A name whose best score is below the cutoff, or for which there is no canonical entry at all, maps to None; a score equal to the cutoff is accepted. If several distinct canonical entries share the best score, the name cannot be resolved and the module's ambiguity error is raised, carrying the tied entries in canonical order. Repeated canonical entries count once. An invalid cutoff is rejected with the project's standard parameter error before any name is examined.

    Input-Output Arguments
    :param names: Iterable[str]. The raw names to reconcile, for example as typed into a form.
    :param canonical: Sequence[str]. The authoritative spellings to match against.
    :param cutoff: float, optional. The minimum similarity for a match to be accepted. Defaults to 0.75.
    :return: Dict[str, Optional[str]]. Each input name mapped to its canonical entry, or to None when nothing is close enough.
    """
    threshold = require_fraction("cutoff", cutoff)
    entries = list(dict.fromkeys(canonical))
    mapping: Dict[str, Optional[str]] = {}
    for name in names:
        scores = {entry: dice_similarity(name, entry) for entry in entries}
        best = max(scores.values(), default=0.0)
        if best < threshold:
            mapping[name] = None
            continue
        tied = [entry for entry, score in scores.items() if score == best]
        if len(tied) > 1:
            raise AmbiguousMatch(name, tied)
        mapping[name] = tied[0]
    return mapping


def unmatched(mapping: Mapping[str, Optional[str]]) -> List[str]:
    """Names from a reconciliation result that found no canonical entry, in input order."""
    return [name for name, entry in mapping.items() if entry is None]


def group_by_entry(mapping: Mapping[str, Optional[str]]) -> Dict[str, List[str]]:
    """Invert a reconciliation result: canonical entry -> every raw spelling mapped to it."""
    groups: Dict[str, List[str]] = {}
    for name, entry in mapping.items():
        if entry is not None:
            groups.setdefault(entry, []).append(name)
    return groups


def top_entries(name: str, canonical: Sequence[str], limit: int = 3) -> List[Tuple[str, float]]:
    """The `limit` canonical entries closest to `name`, best first, ties in canonical order."""
    limit = require_positive_int("limit", limit)
    scored = [(entry, dice_similarity(name, entry)) for entry in dict.fromkeys(canonical)]
    scored.sort(key=lambda pair: -pair[1])
    return scored[:limit]
