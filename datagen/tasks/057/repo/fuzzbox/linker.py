"""Link noisy name mentions to a list of canonical names."""

from functools import lru_cache, partial, reduce
from typing import Dict, Iterable, List, Optional, Sequence

from fuzzbox.memo import DistanceMemo


@lru_cache(maxsize=1024)
def initials(name: str) -> str:
    """Upper-case first letter of every word in a name, e.g. 'ada king' -> 'AK'."""
    return "".join(word[0] for word in name.upper().split())


def same_initials(first: str, second: str) -> bool:
    """True when two multi-word names abbreviate to the same initials."""
    return len(first.split()) > 1 and initials(first) == initials(second)


def link_mentions(mentions: Iterable[str], canon: Sequence[str], memo: DistanceMemo,
                  max_ratio: float = 0.3) -> Dict[str, Optional[str]]:
    """
    Links each mention to the canonical name it most likely refers to. Mentions and canonical names are compared after case folding, and every mention is compared with every canonical name, in order, through the shared distance memo, so the memo's hit and miss counters account for each comparison, including comparisons repeated within one call or across calls. The closest canonical name wins, the earliest one on ties. It is accepted only if its distance divided by the length of the longer of the two compared strings is at most max_ratio; otherwise the mention maps to None, as it does when canon is empty. Raises ValueError if max_ratio is not between 0 and 1.

    Input-Output Arguments
    :param mentions: Iterable[str]. Names as they appear in the text, possibly misspelled or differently capitalized.
    :param canon: Sequence[str]. The canonical names, in priority order.
    :param memo: DistanceMemo. The shared distance memo through which every comparison is made.
    :param max_ratio: float, optional. Highest accepted distance per character, between 0 and 1. Defaults to 0.3.
    :return: Dict[str, Optional[str]]. Maps each mention, as given, to the canonical name as written in canon, or to None.
    """
    if not 0.0 <= max_ratio <= 1.0:
        raise ValueError("max_ratio must be between 0 and 1")
    folded = [name.casefold() for name in canon]
    links: Dict[str, Optional[str]] = {}
    for mention in mentions:
        key = mention.casefold()
        distance_to = partial(memo.lookup, key)
        best: Optional[int] = None
        best_distance = 0
        for index, name in enumerate(folded):
            distance = distance_to(name)
            if best is None or distance < best_distance:
                best, best_distance = index, distance
        if best is None:
            links[mention] = None
            continue
        longest = max(len(key), len(folded[best]), 1)
        links[mention] = canon[best] if best_distance / longest <= max_ratio else None
    return links


def unresolved(links: Dict[str, Optional[str]]) -> List[str]:
    """Mentions that could not be linked, in their original order."""
    return [mention for mention, name in links.items() if name is None]


def mentions_by_name(links: Dict[str, Optional[str]]) -> Dict[str, List[str]]:
    """Group linked mentions under the canonical name they point to."""
    def add(groups: Dict[str, List[str]], item) -> Dict[str, List[str]]:
        mention, name = item
        if name is not None:
            groups.setdefault(name, []).append(mention)
        return groups

    return reduce(add, links.items(), {})
