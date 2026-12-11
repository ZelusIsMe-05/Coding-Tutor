import math

import pytest

from meridian.checks import WordSetError
from meridian.probes import VectorTable, find_intruder


def make_table():
    # The table mean is (4, 4), so the centred vectors are apple (2, 0), pear (1, 1),
    # plum (0, 2) and tram (-3, -3).
    table = VectorTable(width=2)
    table.add("apple", [6, 4])
    table.add("pear", [5, 5])
    table.add("plum", [4, 6])
    table.add("tram", [1, 1])
    return table


def test_word_with_lowest_mean_similarity_is_the_intruder():
    result = find_intruder(make_table(), ["apple", "pear", "plum", "tram"])
    assert result.word == "tram"
    assert result.fit == pytest.approx(-(1 + math.sqrt(2)) / 3)
    assert result.gap == pytest.approx((1 + math.sqrt(2)) / 3)


def test_centring_uses_the_whole_table_not_just_the_probe():
    result = find_intruder(make_table(), ["apple", "plum", "tram"])
    assert result.word == "tram"
    assert result.fit == pytest.approx(-math.sqrt(0.5))
    assert result.gap == pytest.approx(math.sqrt(0.5) / 2)


def test_equal_fits_keep_input_order():
    table = make_table()
    assert find_intruder(table, ["apple", "pear", "plum"]).word == "apple"
    reordered = find_intruder(table, ["plum", "pear", "apple"])
    assert reordered.word == "plum"
    assert reordered.gap == pytest.approx(0.0)


def test_too_few_words_are_rejected_with_the_size_code():
    with pytest.raises(WordSetError) as err:
        find_intruder(make_table(), ["apple", "pear"])
    assert err.value.code == "WS01"


def test_repeated_word_is_reported_before_unknown_words():
    with pytest.raises(WordSetError) as err:
        find_intruder(make_table(), ["apple", "kiwi", "pear", "apple"])
    assert err.value.code == "WS02"
    assert "'apple'" in str(err.value)


def test_unknown_words_are_all_listed_in_input_order():
    with pytest.raises(WordSetError) as err:
        find_intruder(make_table(), ["lime", "apple", "kiwi", "pear"])
    assert err.value.code == "WS03"
    assert str(err.value) == "WS03: not in the table: lime, kiwi"
