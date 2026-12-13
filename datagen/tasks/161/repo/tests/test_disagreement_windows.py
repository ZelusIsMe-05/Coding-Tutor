import pytest

from inkhorn.agreement import Hotspot, disagreement_windows
from inkhorn.errors import AlignmentError


def test_spelling_variants_of_the_same_tag_do_not_disagree():
    first = ["B-PERSON", "I-PERSON", "O", "B-GPE", "_", "B-ORG?"]
    second = ["b-per", "I-PER", "-", "S-LOC", "O", "U-Organization|nested"]
    assert disagreement_windows(first, second, width=2, min_rate=0.1) == []


def test_type_clash_costs_half_of_a_missed_entity():
    first = ["B-PER", "I-PER", "O", "O", "B-LOC", "O"]
    second = ["B-ORG", "I-ORG", "O", "O", "O", "O"]
    assert disagreement_windows(first, second, width=2, min_rate=0.5) == [
        Hotspot(start=0, stop=2, rate=0.5),
        Hotspot(start=3, stop=5, rate=0.5),
        Hotspot(start=4, stop=6, rate=0.5),
    ]


def test_overlapping_windows_are_reported_in_order():
    first = ["O", "B-PER", "I-PER", "O", "B-LOC", "O", "O", "O"]
    second = ["O", "B-PER", "O", "B-ORG", "B-ORG", "O", "O", "O"]
    assert disagreement_windows(first, second, width=4, min_rate=0.5) == [
        Hotspot(start=0, stop=4, rate=0.5),
        Hotspot(start=1, stop=5, rate=0.625),
        Hotspot(start=2, stop=6, rate=0.625),
    ]


def test_default_width_and_threshold():
    first = ["O", "B-PER", "I-PER", "O", "B-LOC", "O", "O", "O"]
    second = ["O", "B-PER", "O", "B-ORG", "B-ORG", "O", "O", "O"]
    assert disagreement_windows(first, second) == [
        Hotspot(start=0, stop=5, rate=0.5),
        Hotspot(start=1, stop=6, rate=0.5),
        Hotspot(start=2, stop=7, rate=0.5),
    ]


def test_text_shorter_than_the_window_has_no_hotspot():
    assert disagreement_windows(["B-PER", "O"], ["O", "B-PER"], width=3, min_rate=0.0) == []


def test_tag_sequences_of_different_length_raise_alignment_error():
    with pytest.raises(AlignmentError):
        disagreement_windows(["O", "O", "O"], ["O", "O"], width=2)


def test_width_below_one_is_rejected():
    with pytest.raises(ValueError):
        disagreement_windows(["O"], ["O"], width=0)
