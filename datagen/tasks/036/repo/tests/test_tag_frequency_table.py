import pytest

from tagtally.report import tag_frequency_table

CORPUS = [
    [("Ana", "PROPN"), ("reads", "VERB"), ("old", "ADJ"), ("books", "NOUN")],
    [("She", "PRON"), ("reads", "VERB"), ("them", "PRON"), (".", "PUNCT")],
]


def test_ties_follow_the_tag_set_order():
    assert tag_frequency_table(CORPUS) == "\n".join([
        "VERB        2   25.0%",
        "PRON        2   25.0%",
        "NOUN        1   12.5%",
        "PROPN       1   12.5%",
        "ADJ         1   12.5%",
        "PUNCT       1   12.5%",
    ])


def test_top_keeps_shares_relative_to_the_whole_corpus():
    assert tag_frequency_table(CORPUS, top=3) == "\n".join([
        "VERB        2   25.0%",
        "PRON        2   25.0%",
        "NOUN        1   12.5%",
    ])


def test_columns_are_fixed_width():
    corpus = [[("rain", "NOUN")] * 30 + [("falls", "VERB")] * 10]
    assert tag_frequency_table(corpus) == "\n".join([
        "NOUN       30   75.0%",
        "VERB       10   25.0%",
    ])


def test_tags_outside_the_tag_set_come_last():
    corpus = [[("a", "NN"), ("b", "X"), ("c", "GW"), ("d", "NOUN")]]
    assert tag_frequency_table(corpus) == "\n".join([
        "NOUN        1   25.0%",
        "X           1   25.0%",
        "GW          1   25.0%",
        "NN          1   25.0%",
    ])


def test_corpus_without_tokens_gives_empty_string():
    assert tag_frequency_table([]) == ""
    assert tag_frequency_table([[], []]) == ""


def test_top_below_one_is_rejected():
    with pytest.raises(ValueError):
        tag_frequency_table(CORPUS, top=0)
