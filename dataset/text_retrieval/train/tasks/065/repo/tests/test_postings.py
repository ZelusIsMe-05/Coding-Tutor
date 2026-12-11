import pytest

from burrow.segment import Segment
from burrow.validation import TermError

INDEX = {
    "river": {3: 2, 10: 1, 11: 4},
    "Straße": {7: 1},
    "bank": {70000: 3, 2: 1},
}


def make_segment():
    return Segment.from_postings(INDEX)


def test_postings_restore_absolute_ascending_doc_ids():
    seg = make_segment()
    assert seg.postings("river") == [(3, 2), (10, 1), (11, 4)]
    assert seg.postings("bank") == [(2, 1), (70000, 3)]


def test_lookup_uses_the_writers_normalization():
    seg = make_segment()
    assert seg.postings("RIVER") == [(3, 2), (10, 1), (11, 4)]
    assert seg.postings("Straße") == [(7, 1)]
    assert seg.postings("STRASSE") == [(7, 1)]


def test_absent_term_has_no_postings():
    assert make_segment().postings("lake") == []


def test_blank_term_raises_the_validation_code():
    with pytest.raises(TermError) as info:
        make_segment().postings("   ")
    assert info.value.code == "T001"


def test_term_with_whitespace_raises_the_validation_code():
    with pytest.raises(TermError) as info:
        make_segment().postings("river bank")
    assert info.value.code == "T002"


def test_overlong_term_is_measured_in_utf8_bytes():
    with pytest.raises(TermError) as info:
        make_segment().postings("é" * 128)
    assert info.value.code == "T003"


def test_round_trip_through_bytes_keeps_postings():
    restored = Segment.from_bytes(make_segment().to_bytes())
    assert restored.postings("river") == [(3, 2), (10, 1), (11, 4)]
    assert restored.postings("bank") == [(2, 1), (70000, 3)]
