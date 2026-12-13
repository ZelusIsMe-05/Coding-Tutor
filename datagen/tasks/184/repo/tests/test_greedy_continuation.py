import pytest

from babbler.ngrams import NgramTable, greedy_continuation
from babbler.smoothing import UnknownSmoother

SENTENCES = [
    "the cat sat".split(),
    "the cat ran".split(),
    "the dog sat".split(),
]


@pytest.fixture
def table():
    return NgramTable.from_sentences(SENTENCES, order=2)


def split(steps):
    steps = list(steps)
    return [word for word, _ in steps], [prob for _, prob in steps]


def test_generation_stops_before_the_end_marker(table):
    words, probs = split(greedy_continuation(table, ["the"]))
    assert words == ["cat", "ran"]
    assert probs == pytest.approx([2 / 3, 0.5])


def test_empty_prompt_starts_from_the_sentence_start(table):
    words, probs = split(greedy_continuation(table, []))
    assert words == ["the", "cat", "ran"]
    assert probs == pytest.approx([1.0, 2 / 3, 0.5])


def test_smoothing_aliases_are_resolved_like_everywhere_else(table):
    words, probs = split(greedy_continuation(table, [], smoothing=" Add-One "))
    assert words == ["the", "cat", "ran"]
    assert probs == pytest.approx([4 / 9, 1 / 3, 0.25])


def test_parameterized_smoothing_name(table):
    words, probs = split(greedy_continuation(table, ["the"], smoothing="Lidstone:0.5"))
    assert words == ["cat", "ran"]
    assert probs == pytest.approx([2.5 / 6, 0.3])


def test_unseen_context_yields_nothing(table):
    assert list(greedy_continuation(table, ["the", "zebra"])) == []


def test_limit_bounds_a_generation_that_never_ends():
    chant = NgramTable.from_sentences([["la", "di", "la", "di", "la", "di", "la"]], order=2)
    words, probs = split(greedy_continuation(chant, [], limit=5))
    assert words == ["la", "di", "la", "di", "la"]
    assert probs == pytest.approx([1.0, 0.75, 1.0, 0.75, 1.0])


def test_unknown_smoothing_name_raises_when_iteration_starts(table):
    steps = greedy_continuation(table, ["the"], smoothing="kneser-ney")
    with pytest.raises(UnknownSmoother):
        next(steps)
    with pytest.raises(UnknownSmoother):
        list(greedy_continuation(table, ["the"], smoothing="lidstone:-1"))
