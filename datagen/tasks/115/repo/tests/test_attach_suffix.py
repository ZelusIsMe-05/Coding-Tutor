import pytest

from affixal.spelling import AmbiguousStressError, attach_suffix


def test_silent_e_is_dropped_only_before_vowel_suffixes():
    assert attach_suffix("make", "ing") == "making"
    assert attach_suffix("Bake", "-ED") == "baked"
    assert attach_suffix("hope", "ful") == "hopeful"


def test_e_after_a_vowel_is_kept():
    assert attach_suffix("free", "ing") == "freeing"
    assert attach_suffix("dye", "ing") == "dyeing"


def test_vowel_y_becomes_i_except_before_i():
    assert attach_suffix("cry", "ed") == "cried"
    assert attach_suffix("happy", "ness") == "happiness"
    assert attach_suffix("cry", "ing") == "crying"
    assert attach_suffix("play", "ed") == "played"


def test_single_syllable_cvc_stems_double_their_last_consonant():
    assert attach_suffix("stop", "ing") == "stopping"
    assert attach_suffix("sun", "y") == "sunny"
    assert attach_suffix("fix", "ing") == "fixing"
    assert attach_suffix("stop", "s") == "stops"


def test_u_after_q_counts_as_a_consonant():
    assert attach_suffix("quit", "ing") == "quitting"
    assert attach_suffix("quiz", "ed") == "quizzed"


def test_longer_cvc_stems_raise_the_stress_error():
    with pytest.raises(AmbiguousStressError):
        attach_suffix("open", "ing")
    with pytest.raises(AmbiguousStressError):
        attach_suffix("equip", "-ed")
    assert attach_suffix("open", "ness") == "openness"


def test_empty_stem_or_suffix_is_rejected():
    with pytest.raises(ValueError):
        attach_suffix("", "ing")
    with pytest.raises(ValueError):
        attach_suffix("walk", "-")
