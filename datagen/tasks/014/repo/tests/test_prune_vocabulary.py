import pytest

from perplex.lm import EmptyVocabularyError, NgramModel


def trained_model():
    model = NgramModel(order=2, k=1.0)
    model.update([
        ["the", "cat", "sat"],
        ["the", "dog", "sat"],
        ["Rex", "sat"],
        ["the", "cat", "ran"],
    ])
    return model


def test_rare_words_and_their_ngrams_are_removed():
    model = trained_model()
    assert model.prune_vocabulary(2) == ["Rex", "dog", "ran"]
    assert model.vocabulary() == ["</s>", "cat", "sat", "the"]
    assert model.count("dog") == 0
    assert model.count("the", "dog") == 0
    assert model.count("<s>", "Rex") == 0
    assert model.count("cat", "ran") == 0
    assert model.count("the", "cat") == 2
    assert model.count("sat", "</s>") == 3


def test_probabilities_are_recomputed_from_the_remaining_counts():
    model = trained_model()
    assert model.prob("cat", ["the"]) == pytest.approx(3 / 10)
    model.prune_vocabulary(2)
    assert model.prob("cat", ["the"]) == pytest.approx(3 / 6)
    assert model.prob("sat", ["cat"]) == pytest.approx(2 / 5)


def test_words_matching_the_keep_pattern_in_full_survive():
    model = trained_model()
    assert model.prune_vocabulary(2, keep=r"[A-Z]\w*") == ["dog", "ran"]
    assert model.vocabulary() == ["</s>", "Rex", "cat", "sat", "the"]
    assert model.count("Rex", "sat") == 1
    assert model.count("<s>", "Rex") == 1


def test_markers_are_never_pruned_and_nothing_rare_gives_empty_list():
    model = NgramModel(order=2)
    model.update([["no", "no", "no"], ["no", "yes"]])
    assert model.prune_vocabulary(3) == ["yes"]
    assert model.count("</s>") == 2
    assert model.count("no", "</s>") == 1
    assert model.count("no", "yes") == 0
    assert model.prune_vocabulary(3) == []
    assert model.vocabulary() == ["</s>", "no"]


def test_pruning_every_word_raises_the_empty_vocabulary_error():
    model = trained_model()
    with pytest.raises(EmptyVocabularyError) as excinfo:
        model.prune_vocabulary(4)
    assert excinfo.value.min_count == 4
    assert excinfo.value.vocabulary_size == 6
    assert model.count("dog") == 1
    assert model.count("the", "dog") == 1
    assert len(model.vocabulary()) == 7


def test_a_kept_word_avoids_the_empty_vocabulary_error():
    model = trained_model()
    assert model.prune_vocabulary(4, keep="the") == ["Rex", "cat", "dog", "ran", "sat"]
    assert model.vocabulary() == ["</s>", "the"]
    assert model.count("<s>", "the") == 3


def test_min_count_below_one_is_a_plain_value_error():
    model = trained_model()
    with pytest.raises(ValueError) as excinfo:
        model.prune_vocabulary(0)
    assert not isinstance(excinfo.value, EmptyVocabularyError)
    assert model.count("dog") == 1
