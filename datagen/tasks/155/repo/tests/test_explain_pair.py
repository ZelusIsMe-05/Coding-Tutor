import pytest

from contour.cooc import CooccurrenceTable, UnknownWordError
from contour.explain import explain_pair


def build_table():
    table = CooccurrenceTable()
    counts = [
        ("cat", "purrs", 3), ("cat", "fed", 2), ("cat", "the", 2), ("cat", "chased", 1),
        ("dog", "barks", 3), ("dog", "fed", 2), ("dog", "the", 2), ("dog", "chased", 2),
        ("car", "drove", 3), ("car", "the", 4), ("car", "parked", 2),
        ("bus", "drove", 2), ("bus", "the", 5), ("bus", "parked", 1), ("bus", "fed", 1),
    ]
    for word, context, count in counts:
        table.add(word, context, count)
    return table


def test_related_words_show_cosine_and_weighted_shared_contexts():
    assert explain_pair(build_table(), "cat", "dog") == (
        "cat ~ dog  (cosine 0.181)\n"
        "  1. fed         0.76  0.59\n"
        "  2. chased      0.31  1.14"
    )


def test_weight_columns_follow_the_order_of_the_words():
    assert explain_pair(build_table(), "dog", "cat") == (
        "dog ~ cat  (cosine 0.181)\n"
        "  1. fed         0.59  0.76\n"
        "  2. chased      1.14  0.31"
    )


def test_default_limit_lists_up_to_three_contexts():
    assert explain_pair(build_table(), "car", "bus") == (
        "car ~ bus  (cosine 0.728)\n"
        "  1. drove       1.18  0.59\n"
        "  2. the         0.56  0.88\n"
        "  3. parked      1.14  0.14"
    )


def test_limit_keeps_the_strongest_shared_contexts():
    assert explain_pair(build_table(), "car", "bus", limit=1) == (
        "car ~ bus  (cosine 0.728)\n"
        "  1. drove       1.18  0.59"
    )


def test_words_without_weighted_shared_contexts_get_only_the_header():
    assert explain_pair(build_table(), "cat", "car") == "cat ~ car  (cosine 0.000)"


def test_unknown_word_raises_the_package_error():
    with pytest.raises(UnknownWordError) as excinfo:
        explain_pair(build_table(), "cat", "zebra")
    assert excinfo.value.word == "zebra"


def test_left_word_is_checked_first():
    with pytest.raises(UnknownWordError) as excinfo:
        explain_pair(build_table(), "yak", "zebra")
    assert excinfo.value.word == "yak"
