import pytest

from mixgram.model import TrigramModel

CORPUS = [
    ["the", "cat", "sat"],
    ["the", "cat", "ran"],
    ["the", "dog", "sat"],
    ["a", "dog", "ran"],
]


def fitted():
    return TrigramModel().fit(CORPUS)


def test_full_history_mixes_all_three_orders():
    model = fitted()
    # trigram 1/2, bigram 1/2, unigram 2/16
    assert model.mixed_prob(["the", "cat"], "sat") == pytest.approx(0.44375)
    assert model.mixed_prob(["dog", "ran", "the", "cat"], "sat") == pytest.approx(0.44375)


def test_short_history_rescales_remaining_weights():
    model = fitted()
    # bigram 1/2 and unigram 2/16 only
    assert model.mixed_prob(["dog"], "sat") == pytest.approx(0.3875)


def test_unseen_context_is_left_out():
    model = fitted()
    # ("sat", "the") never occurred: bigram 2/3 and unigram 2/16 only
    assert model.mixed_prob(["sat", "the"], "cat") == pytest.approx(121 / 240)


def test_seen_context_without_the_word_keeps_its_weight():
    model = fitted()
    # trigram 0/2 and bigram 0/2 still count, unigram 2/16
    assert model.mixed_prob(["the", "cat"], "dog") == pytest.approx(0.01875)


def test_rare_and_unknown_words_use_the_unknown_statistics():
    model = fitted()
    assert model.mixed_prob(["<s>", "<s>"], "a") == pytest.approx(0.221875)
    assert model.mixed_prob(["<s>", "<s>"], "zebra") == pytest.approx(0.221875)
    assert model.mixed_prob(["a", "dog"], "ran") == pytest.approx(0.69375)


def test_empty_history_falls_back_to_unigrams():
    model = fitted()
    assert model.mixed_prob([], "the") == pytest.approx(3 / 16)
    assert model.mixed_prob([], "</s>") == pytest.approx(4 / 16)


def test_unfitted_model_raises_runtime_error():
    with pytest.raises(RuntimeError):
        TrigramModel().mixed_prob(["the"], "cat")
