"""Repairing the ill-formed BIO sequences that the token tagger sometimes produces."""

from typing import Dict, List, Sequence

from tagwick.tagset import BioTag

# An orphan I- tag is promoted to B- only when the tagger was at least this sure.
# Tuned on the 2023 news dev set; lower values let too many fragments through.
ORPHAN_PROMOTION_MIN = 0.72

_TYPE_ALIASES: Dict[str, str] = {
    "PERSON": "PER",
    "ORGANIZATION": "ORG",
    "ORGANISATION": "ORG",
    "GPE": "LOC",
    "LOCATION": "LOC",
    "FAC": "LOC",
    "NORP": "MISC",
}


def canonical_type(etype: str) -> str:
    """Upper-case an entity type and map legacy names onto the project codes.

    PERSON -> PER, ORGANIZATION/ORGANISATION -> ORG, GPE/LOCATION/FAC -> LOC, NORP -> MISC.
    """
    upper = etype.strip().upper()
    return _TYPE_ALIASES.get(upper, upper)


def repair_bio(tags: Sequence[str], confidences: Sequence[float]) -> List[str]:
    """
    Turns a tagger's raw output into a well-formed BIO sequence that uses the project's entity type codes. Every tag is read with the tagger's tag parser, so the BIOES output of the CRF backend is accepted too, and entity types are mapped to their canonical codes before they are compared or written. A B- tag always starts a new entity. An I- tag that continues an open entity of the same canonical type is kept. An orphan I- tag (at the start, after O, or after an entity of another type) starts a new entity if the tagger's confidence for that token reaches the project's promotion threshold, and becomes O otherwise. An empty input gives an empty list.

    Input-Output Arguments
    :param tags: Sequence[str]. The raw tags, one per token.
    :param confidences: Sequence[float]. The tagger's confidence in each token's tag, between 0 and 1.
    :return: List[str]. The repaired tags, such as 'B-PER', 'I-PER' or 'O'. Raises ValueError if the two sequences differ in length; an unreadable tag raises the parser's error.
    """
    if len(tags) != len(confidences):
        raise ValueError("tags and confidences must have the same length")
    repaired: List[str] = []
    open_type = None
    for raw, confidence in zip(tags, confidences):
        tag = BioTag.parse(raw)
        if tag.prefix == "O":
            repaired.append("O")
            open_type = None
            continue
        etype = canonical_type(tag.etype)
        if tag.prefix == "I" and etype == open_type:
            repaired.append(f"I-{etype}")
        elif tag.prefix == "B" or confidence >= ORPHAN_PROMOTION_MIN:
            repaired.append(f"B-{etype}")
            open_type = etype
        else:
            repaired.append("O")
            open_type = None
    return repaired


def count_repairs(original: Sequence[str], repaired: Sequence[str]) -> int:
    """Number of positions where the repaired tag differs from the original string."""
    return sum(1 for before, after in zip(original, repaired) if before != after)


def repair_corpus(sentences: Sequence[Sequence[str]],
                  confidences: Sequence[Sequence[float]]) -> List[List[str]]:
    """Repair every sentence of a corpus; both arguments hold one sequence per sentence."""
    if len(sentences) != len(confidences):
        raise ValueError("one confidence sequence is needed per sentence")
    return [repair_bio(tags, conf) for tags, conf in zip(sentences, confidences)]
