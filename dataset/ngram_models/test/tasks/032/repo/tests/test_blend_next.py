import pytest

from chainlet.blend import Continuation, blend_next
from chainlet.counts import NGramCounter

SENTENCES = [
    ["the", "cat", "sat"],
    ["the", "cat", "ran"],
    ["the", "dog", "sat"],
    ["a", "cat", "sat"],
]


def make_counter():
    return NGramCounter.from_sentences(SENTENCES)


def test_orders_are_mixed_with_the_project_weights():
    # trigram (the, cat): sat 1/2, ran 1/2; bigram (cat): sat 2/3, ran 1/3; unigram: 16 tokens
    result = blend_next(make_counter(), ["the", "cat"], top_k=2)
    assert result == [
        Continuation("sat", 0.7 * 1 / 2 + 0.25 * 2 / 3 + 0.05 * 3 / 16),
        Continuation("ran", 0.7 * 1 / 2 + 0.25 * 1 / 3 + 0.05 * 1 / 16),
    ]


def test_empty_history_is_padded_with_sentence_starts():
    result = blend_next(make_counter(), [], top_k=2)
    assert result == [
        Continuation("the", 0.7 * 3 / 4 + 0.25 * 3 / 4 + 0.05 * 3 / 16),
        Continuation("a", 0.7 * 1 / 4 + 0.25 * 1 / 4 + 0.05 * 1 / 16),
    ]


def test_unseen_contexts_add_nothing_and_weights_are_not_renormalized():
    # (<s>, dog) never occurs, (dog) is followed by sat once
    result = blend_next(make_counter(), ["dog"], top_k=2)
    assert result == [
        Continuation("sat", 0.25 * 1 + 0.05 * 3 / 16),
        Continuation("</s>", 0.05 * 4 / 16),
    ]


def test_equal_scores_are_ordered_alphabetically():
    result = blend_next(make_counter(), ["sat"], top_k=5)
    assert [c.word for c in result] == ["</s>", "cat", "sat", "the", "a"]


def test_each_word_appears_once_with_all_orders_summed():
    result = blend_next(make_counter(), ["the", "cat"], top_k=50)
    assert sorted(c.word for c in result) == ["</s>", "a", "cat", "dog", "ran", "sat", "the"]
    assert sum(c.score for c in result) == pytest.approx(1.0)


def test_only_the_most_recent_words_matter():
    counter = make_counter()
    assert blend_next(counter, ["a", "dog", "the", "cat"]) == blend_next(counter, ["the", "cat"])


def test_non_positive_top_k_is_rejected():
    with pytest.raises(ValueError):
        blend_next(make_counter(), ["the"], top_k=0)
