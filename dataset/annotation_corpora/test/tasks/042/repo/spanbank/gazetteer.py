"""Gazetteer extraction: the surface forms that annotators tagged with each label."""

import re
from collections import Counter, defaultdict
from typing import Dict, List, Tuple

from spanbank.readers import CorpusReader
from spanbank.tagset import TagSet

Gazetteer = Dict[str, List[Tuple[str, int]]]

_SPACE = re.compile(r"\s+")
_EDGE_MARKS = "\"'“”‘’()[]"


def _surface(covered: str) -> str:
    """Collapse whitespace runs (line breaks included) to one space and strip quotes and brackets at both ends."""
    return _SPACE.sub(" ", covered).strip().strip(_EDGE_MARKS).strip()


def harvest_gazetteer(reader: CorpusReader, tagset: TagSet, min_count: int = 1) -> Gazetteer:
    """
    Builds a gazetteer from an annotated corpus: for every tag, the distinct surface forms that annotators marked with it and how many mentions each form has. Raw labels are first mapped onto the tag set the way the project's tag sets resolve labels, and annotations whose label falls outside the set are ignored. When several annotators marked the same span of the same document with the same tag, that mention counts only once. A surface form is the covered text, normalized like every other gazetteer entry. Forms with fewer than `min_count` mentions are dropped, and tags left without any form are omitted. Within a tag, forms are ordered by mention count, highest first, then alphabetically. A `min_count` below one raises ValueError.

    Input-Output Arguments
    :param reader: CorpusReader. Any corpus reader; it provides the document texts and the span annotations.
    :param tagset: TagSet. The tag set that decides which labels are kept and how they are named.
    :param min_count: int, optional. The minimum number of mentions a form needs to be listed. Defaults to 1.
    :return: Dict[str, List[Tuple[str, int]]]. Maps each canonical tag to its (form, mention count) pairs.
    """
    if min_count < 1:
        raise ValueError("min_count must be at least 1")
    seen = set()
    counts = defaultdict(Counter)
    for doc_id, label, start, end, _annotator in reader.annotations():
        tag = tagset.canonical(label)
        if tag is None:
            continue
        mention = (doc_id, start, end, tag)
        if mention in seen:
            continue
        seen.add(mention)
        counts[tag][_surface(reader.text(doc_id)[start:end])] += 1
    result = {}
    for tag, forms in counts.items():
        kept = [(form, n) for form, n in forms.items() if n >= min_count]
        if kept:
            result[tag] = sorted(kept, key=lambda pair: (-pair[1], pair[0]))
    return result


def to_lines(gazetteer: Gazetteer) -> List[str]:
    """Render a gazetteer as 'TAG<TAB>form<TAB>count' lines, tags in alphabetical order."""
    lines = []
    for tag in sorted(gazetteer):
        lines.extend(f"{tag}\t{form}\t{count}" for form, count in gazetteer[tag])
    return lines
