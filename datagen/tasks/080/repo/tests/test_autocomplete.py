import pytest

from sequitur.model import NGramModel

TEA = [
    ["we", "like", "green", "tea"],
    ["we", "like", "green", "tea"],
    ["we", "like", "black", "tea"],
    ["we", "like", "black", "coffee"],
    ["they", "like", "mint", "tea"],
]


def tea_model():
    # coffee, they and mint occur once, so they become the unknown-word symbol.
    return NGramModel(order=2, min_word_count=2).fit(TEA)


def test_completion_from_empty_history_follows_most_frequent_words():
    # after "like": green 2, black 2 -> alphabetical tie-break picks "black"
    assert tea_model().autocomplete([]) == ["we", "like", "black", "tea"]


def test_end_of_sentence_stops_without_being_returned():
    model = tea_model()
    assert model.autocomplete(["we"]) == ["like", "black", "tea"]
    assert model.autocomplete(["green", "tea"]) == []


def test_uncertain_prediction_ends_the_completion():
    model = NGramModel(order=2, min_word_count=1).fit([
        ["red", "apple"], ["red", "cherry"], ["red", "wine"],
        ["ripe", "pear"], ["ripe", "pear"], ["ripe", "plum"], ["ripe", "fig"], ["ripe", "kiwi"],
    ])
    assert model.autocomplete(["red"]) == []  # best continuation holds 1/3
    assert model.autocomplete(["ripe"]) == ["pear"]  # best continuation holds 2/5


def test_unknown_history_word_uses_the_unknown_context():
    model = NGramModel(order=2, min_word_count=2).fit([
        ["alice", "sings", "loudly"],
        ["bob", "sings", "loudly"],
        ["carol", "sings", "loudly"],
    ])
    assert model.autocomplete(["dave"]) == ["sings", "loudly"]


def test_context_is_padded_and_spans_order_minus_one_words():
    model = NGramModel(order=3, min_word_count=1).fit([
        "the old man ran off".split(),
        "the young man sat down".split(),
        "a tall man sat down".split(),
    ])
    assert model.autocomplete(["see", "the", "old", "man"]) == ["ran", "off"]
    assert model.autocomplete([]) == ["the", "old", "man", "ran", "off"]


def test_max_words_caps_the_completion():
    model = tea_model()
    assert model.autocomplete([], max_words=2) == ["we", "like"]
    assert model.autocomplete(["we"], max_words=0) == []
    with pytest.raises(ValueError):
        model.autocomplete([], max_words=-1)


def test_unseen_context_gives_empty_completion():
    model = NGramModel(order=2, min_word_count=1).fit([["hello", "world"]])
    assert model.autocomplete(["hello"]) == ["world"]
    assert model.autocomplete(["world", "peace"]) == []
