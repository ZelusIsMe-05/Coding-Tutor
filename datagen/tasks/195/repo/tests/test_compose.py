import pytest

from ambit.space import Composition, WordSpace


def make_space():
    return WordSpace.from_mapping({
        "red": [3.0, 0.0, 3.0],
        "wine": [0.0, 3.0, 3.0],
        "Café": [2.0, 1.0, 0.0],
        "1990s": [0.0, 5.0, 2.0],
    })


def test_default_mode_averages_the_word_vectors():
    assert make_space().compose("red wine") == [1.5, 1.5, 3.0]


def test_sum_and_product_modes():
    space = make_space()
    assert space.compose("red wine", Composition.SUM) == [3.0, 3.0, 6.0]
    assert space.compose("red wine", Composition.PRODUCT) == [0.0, 0.0, 9.0]


def test_words_are_normalized_like_the_vocabulary():
    space = make_space()
    assert space.compose("Café's 1990s,", Composition.SUM) == [2.0, 6.0, 2.0]
    assert space.compose("CAFÉ") == [2.0, 1.0, 0.0]
    assert space.compose("(1980s)") == [0.0, 5.0, 2.0]


def test_unknown_words_are_skipped_and_repeats_count():
    assert make_space().compose("red red unknown wine") == [2.0, 1.0, 3.0]


def test_phrase_without_known_words_raises_key_error():
    space = make_space()
    for phrase in ("blue cheese", "", "... !!"):
        with pytest.raises(KeyError):
            space.compose(phrase)


def test_result_does_not_share_storage_with_the_space():
    space = make_space()
    for mode in Composition:
        vector = space.compose("red", mode)
        vector[0] = 99.0
        assert space.compose("red", mode) == [3.0, 0.0, 3.0]
