import math

import pytest

from analogon.errors import NoKnownWords
from analogon.space import Pooling, VectorStore, phrase_neighbours

R2 = 1 / math.sqrt(2)


def make_store():
    store = VectorStore(dim=3)
    store.add("ice", [2, 0, 0])
    store.add("cream", [0, 2, 0])
    store.add("dessert", [1, 1, 0])
    store.add("gelato", [1, 1, 1])
    store.add("butter", [0, 1, 0])
    store.add("frost", [1, 0, 0])
    store.add("milk", [0, 2, 1])
    store.add("void", [0, 0, 0])
    return store


def words(pairs):
    return [word for word, _ in pairs]


def test_mean_pooled_phrase_ranks_by_cosine():
    result = phrase_neighbours(make_store(), "ice cream")
    assert words(result) == ["dessert", "gelato", "butter"]
    assert [score for _, score in result] == pytest.approx([1.0, 2 / math.sqrt(6), R2])


def test_head_pooling_uses_the_last_known_word():
    result = phrase_neighbours(make_store(), "ice cream", pooling=Pooling.HEAD)
    assert words(result) == ["butter", "milk", "dessert"]
    assert [score for _, score in result] == pytest.approx([1.0, 2 / math.sqrt(5), R2])


def test_joined_and_punctuated_words_are_split_and_normalized():
    result = phrase_neighbours(make_store(), "Ice-Cream!", k=4)
    assert words(result) == ["dessert", "gelato", "butter", "frost"]


def test_unknown_words_are_skipped():
    result = phrase_neighbours(make_store(), "ice zzyzx", k=3)
    assert words(result) == ["frost", "dessert", "gelato"]
    assert [score for _, score in result] == pytest.approx([1.0, R2, 1 / math.sqrt(3)])


def test_zero_vector_scores_zero_and_phrase_words_are_excluded():
    result = phrase_neighbours(make_store(), "ice_cream", k=10)
    assert words(result) == ["dessert", "gelato", "butter", "frost", "milk", "void"]
    assert result[-1] == ("void", 0.0)


def test_phrase_without_known_words_raises_the_project_error():
    store = make_store()
    with pytest.raises(NoKnownWords):
        phrase_neighbours(store, "zzyzx qwopp")
    with pytest.raises(NoKnownWords):
        phrase_neighbours(store, " - / ")


def test_non_positive_k_is_rejected():
    with pytest.raises(ValueError):
        phrase_neighbours(make_store(), "ice cream", k=0)
