"""Corpus-level inventories of the entity mentions found in tagged sentences."""

from collections import Counter, defaultdict
from typing import DefaultDict, Iterable, List, NamedTuple, Sequence, Tuple

from spanlore.mentions import canonical_label, surface_form
from spanlore.schemes import resolve_scheme

TaggedSentence = Sequence[Tuple[str, str]]


class EntityStat(NamedTuple):
    """One inventory row: an entity type, its mention count and its most frequent mention text."""

    label: str
    mentions: int
    top_surface: str


def _top_surface(surfaces: Counter) -> str:
    """Return the most frequent mention text, breaking ties alphabetically."""
    return min(surfaces.items(), key=lambda item: (-item[1], item[0]))[0]


def entity_inventory(sentences: Iterable[TaggedSentence], scheme: str = "bio",
                     min_count: int = 1) -> List[EntityStat]:
    """
    Builds an inventory of the entity types mentioned in a tagged corpus. Each sentence is a sequence of (token, tag) pairs whose tags are written in the tagging scheme named by scheme; scheme names are looked up the same way as everywhere else in the project (aliases and any letter case are accepted), and an unknown name raises the project's lookup error for schemes. Entity codes are mapped onto the project's canonical entity types before counting, so corpora that use different codes for the same type are counted together. For each type the row gives its number of mentions and its most frequent mention text, where mention texts are normalized the same way as other mention strings in the project and ties between texts go to the alphabetically first one. Types with fewer than min_count mentions are left out, and rows are sorted by mention count, highest first, then by type label.

    Input-Output Arguments
    :param sentences: Iterable[TaggedSentence]. The corpus, one sequence of (token, tag) pairs per sentence.
    :param scheme: str, optional. Name of the tagging scheme the tags are written in. Defaults to "bio".
    :param min_count: int, optional. Minimum number of mentions a type needs to be listed. Defaults to 1.
    :return: List[EntityStat]. One row per kept type, holding its label, its mention count and its most frequent normalized mention text.
    """
    tag_scheme = resolve_scheme(scheme)
    mentions: Counter = Counter()
    surfaces: DefaultDict[str, Counter] = defaultdict(Counter)
    for sentence in sentences:
        tokens = [token for token, _ in sentence]
        tags = [tag for _, tag in sentence]
        for code, start, end in tag_scheme.decode(tags):
            label = canonical_label(code)
            mentions[label] += 1
            surfaces[label][surface_form(tokens[start:end])] += 1
    rows = [EntityStat(label, count, _top_surface(surfaces[label]))
            for label, count in mentions.items() if count >= min_count]
    rows.sort(key=lambda row: (-row.mentions, row.label))
    return rows


def format_inventory(rows: Sequence[EntityStat]) -> str:
    """Render inventory rows as an aligned plain-text table."""
    if not rows:
        return "(no entities)"
    width = max(len(row.label) for row in rows)
    return "\n".join(f"{row.label:<{width}}  {row.mentions:>5}  {row.top_surface}" for row in rows)


def merge_counts(*inventories: Sequence[EntityStat]) -> Counter:
    """Sum the mention counts of each type over several inventories."""
    total: Counter = Counter()
    for rows in inventories:
        for row in rows:
            total[row.label] += row.mentions
    return total
