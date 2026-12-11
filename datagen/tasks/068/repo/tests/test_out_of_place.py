import pytest

from glottal.profile import CharProfile


def reference():
    return CharProfile(n=2, size=6).feed("the cat sat on the mat")


def document():
    return CharProfile(n=2, size=4).feed("that hat")


def test_distance_adds_rank_shifts_and_penalties():
    assert reference().out_of_place(document()) == 13


def test_document_ranking_follows_its_current_size():
    doc = document()
    doc.size = 6
    assert reference().out_of_place(doc) == 15


def test_penalty_is_the_length_of_the_reference_ranking():
    ref = reference()
    ref.size = 3
    assert ref.out_of_place(document()) == 7


def test_distance_is_measured_from_the_reference_side():
    assert document().out_of_place(reference()) == 17


def test_same_ranking_gives_zero_whatever_the_word_order():
    same = CharProfile(n=2, size=6).feed("The MAT sat on the cat!")
    assert reference().out_of_place(same) == 0


def test_empty_profiles_raise_the_dedicated_error():
    with pytest.raises(CharProfile.EmptyProfile):
        CharProfile(n=2).out_of_place(document())
    with pytest.raises(CharProfile.EmptyProfile):
        document().out_of_place(CharProfile(n=2).feed("42 ?!"))
