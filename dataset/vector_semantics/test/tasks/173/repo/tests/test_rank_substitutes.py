import pytest

from vecstash.table import OutOfVocabulary, QuantizedTable


def make_table():
    # step 0.5 keeps every component below exactly representable as a byte code
    table = QuantizedTable(dims=3, step=0.5)
    table.add("king", [3.0, 1.0, 0.0], count=10)
    table.add("queen", [2.0, 2.0, 0.0], count=6)
    table.add("prince", [1.0, 0.0, 0.0], count=3)
    table.add("apple", [0.0, -1.0, 3.0], count=8)
    return table


def test_ranks_candidates_by_cosine_of_decoded_vectors():
    table = make_table()
    # cos(king, prince) = 3/sqrt(10), cos(king, queen) = 8/sqrt(80), cos(king, apple) = -1/10
    assert table.rank_substitutes("king", ["apple", "queen", "prince"]) == [
        ("prince", 0.9487),
        ("queen", 0.8944),
        ("apple", -0.1),
    ]


def test_words_are_normalized_and_repeated_candidates_dropped():
    table = make_table()
    table.add("New York", [2.0, 0.0, 1.0], count=4)
    result = table.rank_substitutes("KING ", ["Queen", "queen ", "new   York", "QUEEN"])
    # cos(king, new_york) = 6/sqrt(50)
    assert result == [("queen", 0.8944), ("new_york", 0.8485)]


def test_query_word_and_unknown_candidates_are_skipped():
    table = make_table()
    assert table.rank_substitutes("queen", ["Queen", "dragon", "king"]) == [("king", 0.8944)]


def test_ties_prefer_frequent_words_then_alphabetical_order():
    table = make_table()
    table.add("monarch", [2.0, 2.0, 0.0], count=9)
    table.add("sovereign", [4.0, 4.0, 0.0], count=6)
    assert table.rank_substitutes("king", ["sovereign", "queen", "monarch"]) == [
        ("monarch", 0.8944),
        ("queen", 0.8944),
        ("sovereign", 0.8944),
    ]


def test_all_zero_vector_has_zero_similarity():
    table = make_table()
    table.add("blank", [0.0, 0.0, 0.0])
    assert table.rank_substitutes("king", ["apple", "blank", "prince"]) == [
        ("prince", 0.9487),
        ("blank", 0.0),
        ("apple", -0.1),
    ]


def test_unknown_query_word_raises_out_of_vocabulary():
    table = make_table()
    with pytest.raises(OutOfVocabulary):
        table.rank_substitutes("emperor", ["king", "queen"])
