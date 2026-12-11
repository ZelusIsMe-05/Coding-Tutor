"""Agreement measures between two annotators' span annotations."""

from typing import Dict, Iterable, List, Tuple

from markable.tagset import ENTITY_TYPES, export_code

Span = Tuple[str, int, int, str]  # (doc_id, start, end, label)


def overlaps(first: Span, second: Span) -> bool:
    """True when two spans share at least one character of the same document."""
    return first[0] == second[0] and first[1] < second[2] and second[1] < first[2]


def code_matches(first: Iterable[Span], second: Iterable[Span]) -> int:
    """Count spans both annotators marked at the same offsets with the same export code."""
    left = {(doc, start, end, export_code(label)) for doc, start, end, label in first}
    right = {(doc, start, end, export_code(label)) for doc, start, end, label in second}
    return len(left & right)


def category_agreement(first: Iterable[Span], second: Iterable[Span]) -> Dict[str, float]:
    """
    Measures how well two annotators agree on each coarse entity category of the project's tag set. Every span label is first mapped to its coarse category, so two different labels of the same category on the same offsets count as agreement, and duplicate spans that collapse to the same category count once. For each category used by either annotator, the score is the Dice coefficient (pairwise F1) between the two annotators' sets of (document, start, end) spans of that category; a category marked by only one annotator scores 0.0. A label outside the tag set raises ValueError whose message lists the offending labels sorted and comma-separated. Two empty inputs give an empty dict.

    Input-Output Arguments
    :param first: Iterable[Span]. Spans of the first annotator as (doc_id, start, end, label) tuples.
    :param second: Iterable[Span]. Spans of the second annotator in the same layout.
    :return: Dict[str, float]. Agreement between 0.0 and 1.0 for each coarse category.
    """
    category_of = {label: category for label, (_code, category) in ENTITY_TYPES.items()}
    first, second = list(first), list(second)
    unknown = {span[3] for span in first + second} - category_of.keys()
    if unknown:
        raise ValueError(f"labels outside the tag set: {', '.join(sorted(unknown))}")
    left = {(doc, start, end, category_of[label]) for doc, start, end, label in first}
    right = {(doc, start, end, category_of[label]) for doc, start, end, label in second}
    categories = {span[3] for span in left | right}
    by_left = {cat: {span[:3] for span in left if span[3] == cat} for cat in categories}
    by_right = {cat: {span[:3] for span in right if span[3] == cat} for cat in categories}
    return {
        cat: 2 * len(by_left[cat] & by_right[cat]) / (len(by_left[cat]) + len(by_right[cat]))
        for cat in sorted(categories)
    }


def disagreements(first: Iterable[Span], second: Iterable[Span]) -> List[Tuple[str, int, int]]:
    """Return (doc_id, start, end) offsets marked by exactly one annotator, sorted."""
    left = {span[:3] for span in first}
    right = {span[:3] for span in second}
    return sorted(left ^ right)
