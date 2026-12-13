import pytest

from tagwick.repair import repair_bio
from tagwick.tagset import UnknownTagError


def test_well_formed_tags_pass_through():
    tags = ["B-PER", "I-PER", "O", "B-LOC", "I-LOC"]
    assert repair_bio(tags, [0.9] * 5) == tags
    assert repair_bio([], []) == []


def test_legacy_types_are_mapped_to_project_codes():
    tags = ["B-PERSON", "I-PER", "O", "B-gpe", "I-LOCATION"]
    confidences = [0.9, 0.1, 0.9, 0.9, 0.1]
    assert repair_bio(tags, confidences) == ["B-PER", "I-PER", "O", "B-LOC", "I-LOC"]


def test_bioes_output_is_folded_onto_bio():
    tags = ["S-ORG", "B-LOC", "E-LOC", "S-PER"]
    assert repair_bio(tags, [0.3] * 4) == ["B-ORG", "B-LOC", "I-LOC", "B-PER"]


def test_orphan_promotion_uses_the_project_threshold():
    assert repair_bio(["O", "I-MISC"], [0.99, 0.72]) == ["O", "B-MISC"]
    assert repair_bio(["O", "I-MISC"], [0.99, 0.70]) == ["O", "O"]


def test_orphan_after_another_type_starts_or_drops_an_entity():
    tags = ["B-PER", "I-LOC", "I-LOC"]
    assert repair_bio(tags, [0.9, 0.8, 0.1]) == ["B-PER", "B-LOC", "I-LOC"]
    assert repair_bio(tags, [0.9, 0.6, 0.95]) == ["B-PER", "O", "B-LOC"]


def test_dropped_orphan_closes_the_entity():
    tags = ["I-ORG", "I-ORG", "I-ORG"]
    assert repair_bio(tags, [0.65, 0.65, 0.8]) == ["O", "O", "B-ORG"]


def test_length_mismatch_raises_value_error():
    with pytest.raises(ValueError):
        repair_bio(["B-PER", "I-PER"], [0.9])


def test_unreadable_tag_raises_parser_error():
    with pytest.raises(UnknownTagError):
        repair_bio(["B-PER", "X-PER"], [0.9, 0.9])
