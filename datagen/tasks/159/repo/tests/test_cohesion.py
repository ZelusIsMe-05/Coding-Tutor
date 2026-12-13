import pytest

from lexorbit.table import EmbeddingTable


def make_table() -> EmbeddingTable:
    return EmbeddingTable(dim=2, vectors={
        "King": (3.0, 4.0),
        "queen": (4.0, 3.0),
        "New York": (0.0, 2.0),
        "1990s": (1.0, 0.0),
        "void": (0.0, 0.0),
    })


def test_mean_cosine_of_a_pair():
    assert make_table().cohesion(["king", "queen"]) == pytest.approx(0.96)


def test_spelling_variants_are_normalized_like_the_table():
    # king-queen 0.96, king-new_york 0.8, queen-new_york 0.6
    assert make_table().cohesion(["KING ", "Queen", "new-york"]) == pytest.approx(2.36 / 3)


def test_digits_fold_onto_the_same_entry():
    assert make_table().cohesion(["2010s", "queen"]) == pytest.approx(0.8)


def test_variants_of_one_entry_are_used_once():
    assert make_table().cohesion(["new york", "NEW-YORK", "queen"]) == pytest.approx(0.6)


def test_unknown_words_are_ignored():
    assert make_table().cohesion(["king", "zebra", "queen"]) == pytest.approx(0.96)


def test_pairs_with_a_zero_vector_count_as_zero():
    assert make_table().cohesion(["king", "queen", "void"]) == pytest.approx(0.32)


def test_fewer_than_two_known_words_raise():
    table = make_table()
    with pytest.raises(ValueError):
        table.cohesion(["king", "KING", "zebra"])
    with pytest.raises(ValueError):
        table.cohesion([])
