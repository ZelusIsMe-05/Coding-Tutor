import pytest

from sievelet.bags import BagSieve, SieveInputError

WORDS = ["stove", "notes", "zebra", "store", "tones", "atone", "stun"]


def test_keeps_close_words_ordered_by_distance_then_alphabetically():
    sieve = BagSieve()
    assert sieve.within_bag_distance("stone", WORDS, 1) == [
        ("notes", 0),
        ("tones", 0),
        ("atone", 1),
        ("store", 1),
        ("stove", 1),
    ]


def test_repeated_letters_are_counted_as_a_multiset():
    sieve = BagSieve()
    result = sieve.within_bag_distance("letter", ["later", "leter", "lettre", "letter"], 1)
    assert result == [("letter", 0), ("lettre", 0), ("leter", 1)]


def test_duplicates_are_kept_and_case_matters():
    sieve = BagSieve()
    assert sieve.within_bag_distance("abc", iter(["cab", "CAB", "cab"]), 0) == [("cab", 0), ("cab", 0)]


def test_blank_query_is_rejected_with_its_code():
    with pytest.raises(SieveInputError) as excinfo:
        BagSieve().within_bag_distance("   ", ["stone"], 2)
    assert excinfo.value.code == "S02"


def test_word_over_the_sieve_length_limit_is_rejected():
    sieve = BagSieve(max_length=6)
    with pytest.raises(SieveInputError) as excinfo:
        sieve.within_bag_distance("stone", ["notes", "stonewall"], 9)
    assert excinfo.value.code == "S03"


def test_non_string_word_rejects_the_whole_call():
    sieve = BagSieve()
    with pytest.raises(SieveInputError) as excinfo:
        sieve.within_bag_distance("stone", ["notes", 42], 1)
    assert excinfo.value.code == "S01"


def test_negative_max_edits_raises_value_error():
    with pytest.raises(ValueError):
        BagSieve().within_bag_distance("stone", ["notes"], -1)
