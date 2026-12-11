import pytest

from verbatim.locate import find_quote

CHRONICLE = "In 1066, the Normans crossed the Channel. The battle of Hastings followed soon after."


def test_exact_passage_is_found_with_document_offsets():
    hit = find_quote("the battle of Hastings", CHRONICLE)
    assert (hit.start, hit.end) == (42, 64)
    assert hit.score == pytest.approx(1.0)
    assert hit.excerpt(CHRONICLE) == "The battle of Hastings"


def test_differing_function_words_cost_little():
    document = "It was a battle at Hastings."
    hit = find_quote("the battle of Hastings", document)
    assert (hit.start, hit.end) == (7, 27)
    assert hit.score == pytest.approx(0.8)


def test_a_differing_number_costs_more_than_a_word():
    assert find_quote("crossed in 1066", "They crossed in 1067.", threshold=0.6) is None
    hit = find_quote("crossed in 1066", "They crossed in 1066.", threshold=0.6)
    assert (hit.start, hit.end, hit.score) == (5, 20, pytest.approx(1.0))


def test_ocr_misreadings_still_match():
    hit = find_quote("a modern history", "A rnodern history of Wales")
    assert (hit.start, hit.end) == (0, 17)
    assert hit.score == pytest.approx(1.0)
    hit = find_quote("the year 1066", "The year lO66 began")
    assert (hit.start, hit.end) == (0, 13)
    assert hit.score == pytest.approx(1.0)


def test_case_and_accents_are_folded_but_offsets_are_original():
    document = "Paris: the naïve Café culture of 1900"
    hit = find_quote("naive cafe culture", document)
    assert (hit.start, hit.end) == (11, 29)
    assert hit.excerpt(document) == "naïve Café culture"


def test_earliest_of_equally_good_passages_wins():
    document = "A red fox runs; a red fox jumps; a red fox jumps."
    hit = find_quote("red fox jumps", document)
    assert (hit.start, hit.end) == (18, 31)


def test_no_qualifying_passage_gives_none():
    assert find_quote("the battle of Hastings", "Hastings") is None
    assert find_quote("red fox jumps", "blue whales sing loudly") is None


def test_bad_threshold_or_empty_quotation_is_rejected():
    with pytest.raises(ValueError):
        find_quote("red fox", "a red fox", threshold=0)
    with pytest.raises(ValueError):
        find_quote("red fox", "a red fox", threshold=1.5)
    with pytest.raises(ValueError):
        find_quote("...", "a red fox")
