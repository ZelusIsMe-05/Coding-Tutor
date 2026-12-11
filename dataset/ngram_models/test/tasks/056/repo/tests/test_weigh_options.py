import pytest

from cadence.model import BigramModel

SENTENCES = [
    ["we", "saw", "their", "dog"],
    ["their", "dog", "ran", "there"],
    ["we", "ran", "there"],
]
# 14 counted tokens and 7 word types (end marker included), so the unigram
# estimate of a word seen c times is (c + 1) / 22.


def make_model(discount=0.75):
    return BigramModel(discount=discount).fit(SENTENCES)


def unpack(scored):
    words = [word for word, _ in scored]
    scores = [score for _, score in scored]
    return words, scores


def test_left_and_right_context_are_combined():
    words, scores = unpack(make_model().weigh_options("saw", ["there", "their", "they're"], following="dog"))
    assert words == ["their", "there", "they're"]
    # ln(31/88) + ln(119/176), ln(9/88) + ln(9/176), ln(3/88) + ln(3/22)
    assert scores == pytest.approx([-1.434710, -5.253372, -5.371155], abs=1e-6)


def test_without_following_word_only_the_left_bigram_counts():
    words, scores = unpack(make_model().weigh_options("saw", ["there", "their"]))
    assert words == ["their", "there"]
    assert scores == pytest.approx([-1.043350, -2.280112], abs=1e-6)


def test_unseen_history_falls_back_to_word_frequency():
    words, scores = unpack(make_model().weigh_options("cat", ["saw", "dog"]))
    assert words == ["dog", "saw"]
    assert scores == pytest.approx([-1.992430, -2.397895], abs=1e-6)


def test_scores_follow_the_current_discount():
    model = make_model()
    model.discount = 0.5
    words, scores = unpack(model.weigh_options("saw", ["there", "their"]))
    assert words == ["their", "there"]
    # ln(25/44) and ln(3/44)
    assert scores == pytest.approx([-0.565314, -2.685577], abs=1e-6)


def test_ties_keep_option_order_and_duplicates_count_once():
    model = make_model()
    words, scores = unpack(model.weigh_options("ran", ["dog", "we", "dog"]))
    assert words == ["dog", "we"]
    assert scores == pytest.approx([-2.973259, -2.973259], abs=1e-6)
    assert [word for word, _ in model.weigh_options("ran", ["we", "dog"])] == ["we", "dog"]


def test_empty_options_are_rejected():
    with pytest.raises(ValueError):
        make_model().weigh_options("saw", [])
