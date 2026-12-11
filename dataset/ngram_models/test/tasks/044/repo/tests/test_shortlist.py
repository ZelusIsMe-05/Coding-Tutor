import pytest

from foreword.suggest import Autocomplete

SENTENCES = [
    ["The", "cat", "sat"],
    ["the", "cat", "ran"],
    ["a", "cat", "sat"],
    ["the", "dog", "sat", "down"],
    ["we", "fed", "the", "fish"],
]


def trained():
    model = Autocomplete()
    model.train(SENTENCES)
    return model


def assert_suggestions(result, expected):
    assert [word for word, _ in result] == [word for word, _ in expected]
    assert [p for _, p in result] == pytest.approx([p for _, p in expected])


def test_ties_go_to_the_continuation_seen_first():
    # "sat" followed "the cat" before "ran" did, so it wins the tie despite the alphabet.
    assert_suggestions(trained().shortlist(["The", "cat"]), [("sat", 0.5), ("ran", 0.5)])


def test_empty_history_is_the_start_of_a_sentence():
    assert_suggestions(trained().shortlist([]), [("the", 0.6), ("a", 0.2), ("we", 0.2)])
    assert_suggestions(trained().shortlist([], k=1), [("the", 0.6)])


def test_short_history_is_padded_and_lower_cased():
    # Sentence-initial "The" is never followed by "fish", unlike "the" in the middle of a sentence.
    assert_suggestions(trained().shortlist(["The"]), [("cat", 2 / 3), ("dog", 1 / 3)])


def test_only_the_last_two_words_matter():
    assert_suggestions(trained().shortlist(["we", "fed", "the"]), [("fish", 1.0)])


def test_unseen_context_backs_off_one_word_at_a_time():
    assert_suggestions(trained().shortlist(["a", "dog"]), [("sat", 1.0)])


def test_full_backoff_ranks_all_words_including_the_end_marker():
    result = trained().shortlist(["purple", "unicorn"], k=5)
    assert_suggestions(
        result,
        [("</s>", 5 / 22), ("the", 4 / 22), ("cat", 3 / 22), ("sat", 3 / 22), ("ran", 1 / 22)],
    )


def test_untrained_model_and_invalid_k():
    assert Autocomplete().shortlist(["hello"]) == []
    with pytest.raises(ValueError):
        trained().shortlist(["the"], k=0)
