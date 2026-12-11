import pytest

from vectura.checks import MAX_WINDOW
from vectura.cooc import count_cooccurrences
from vectura.errors import VecturaError
from vectura.text import OOV


def test_pairs_are_tokenized_and_recorded_symmetrically():
    matrix = count_cooccurrences(["The cat sat.", "the cat ran!"])
    assert matrix.vocabulary() == ["cat", "ran", "sat", "the"]
    assert matrix.weight("the", "cat") == pytest.approx(2.0)
    assert matrix.weight("cat", "the") == pytest.approx(2.0)
    assert matrix.weight("the", "sat") == pytest.approx(0.5)
    assert matrix.weight("cat", "ran") == pytest.approx(1.0)


def test_weights_decay_linearly_across_the_window():
    matrix = count_cooccurrences(["owls hunt small mice"], window=3)
    assert matrix.weight("owls", "hunt") == pytest.approx(1.0)
    assert matrix.weight("owls", "small") == pytest.approx(2 / 3)
    assert matrix.weight("owls", "mice") == pytest.approx(1 / 3)
    assert matrix.weight("hunt", "mice") == pytest.approx(2 / 3)


def test_numbers_are_not_tokens():
    matrix = count_cooccurrences(["In 1999 Rome fell"], window=1)
    assert matrix.vocabulary() == ["fell", "in", "rome"]
    assert matrix.weight("in", "rome") == pytest.approx(1.0)


def test_rare_words_become_placeholder_and_keep_their_position():
    matrix = count_cooccurrences(["the cat sat", "the dog sat"], window=2, min_count=2)
    assert matrix.vocabulary() == [OOV, "sat", "the"]
    assert matrix.weight("the", OOV) == pytest.approx(2.0)
    assert matrix.weight(OOV, "sat") == pytest.approx(2.0)
    assert matrix.weight("the", "sat") == pytest.approx(1.0)
    assert "cat" not in matrix


def test_windows_do_not_cross_sentences():
    matrix = count_cooccurrences(["red fox", "blue sky"], window=3)
    assert matrix.weight("fox", "blue") == 0.0
    assert matrix.weight("red", "fox") == pytest.approx(1.0)


def test_unsupported_window_reports_the_project_error_code():
    for bad in (0, MAX_WINDOW + 1):
        with pytest.raises(VecturaError) as info:
            count_cooccurrences(["a quiet night"], window=bad)
        assert info.value.code == "window-out-of-range"


def test_empty_corpus_gives_empty_matrix():
    matrix = count_cooccurrences([])
    assert len(matrix) == 0
    assert matrix.vocabulary() == []
