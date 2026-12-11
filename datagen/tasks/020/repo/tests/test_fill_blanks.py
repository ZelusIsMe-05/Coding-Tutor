import pytest

from trigrove.generate import fill_blanks
from trigrove.model import NgramModel

CORPUS = [
    "The cat's bowl is empty.",
    "The dog's bowl is full.",
    "The cat sat on the mat.",
    "The cat sat on the sofa.",
    "In 1999 the dog barked.",
    "In 2003, the dog slept.",
    "My cat's toy is lost.",
    "Your cat's toy is new.",
]


@pytest.fixture
def model():
    return NgramModel(order=3).fit(CORPUS)


def test_numbers_before_a_blank_are_read_like_the_training_text(model):
    # "1987" must become the same number marker the model saw after "in"
    assert fill_blanks(model, "Back in 1987 the $animal barked.") == "Back in 1987 the dog barked."


def test_possessive_before_a_blank_is_a_token_of_its_own(model):
    assert fill_blanks(model, "Her cat's $thing is lost.") == "Her cat's toy is lost."


def test_blanks_fill_left_to_right_and_repeated_names_are_reused(model):
    text = "$a ${b} sat on the $c, then $a left."
    assert fill_blanks(model, text) == "the cat sat on the mat, then the left."


def test_escaped_dollars_stay_literal_and_money_counts_as_a_number(model):
    assert fill_blanks(model, "In $$2003, the $who slept.") == "In $2003, the dog slept."


def test_text_without_blanks_only_unescapes_dollars(model):
    assert fill_blanks(model, "Nothing to fill, it costs $$5.") == "Nothing to fill, it costs $5."


def test_unpredictable_blank_raises_key_error_with_its_name(model):
    with pytest.raises(KeyError) as excinfo:
        fill_blanks(model, "A zebra $x ran.")
    assert excinfo.value.args == ("x",)
