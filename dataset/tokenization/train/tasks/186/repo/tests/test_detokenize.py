from rejoinder import Detokenizer


def test_brackets_currency_and_closing_punctuation_attach():
    tokens = ["He", "paid", "$", "5", "(", "in", "cash", ")", "."]
    assert Detokenizer.default().detokenize(tokens) == "He paid $5 (in cash)."


def test_clitics_attach_regardless_of_case_and_curly_apostrophes():
    tokens = ["I", "do", "N’T", "know", ",", "but", "it", "’s", "late"]
    assert Detokenizer.default().detokenize(tokens) == "I doN’T know, but it’s late"


def test_hyphens_and_slashes_stick_to_both_neighbours():
    tokens = ["a", "state", "-", "of", "-", "the", "-", "art", "and", "/", "or", "fix"]
    assert Detokenizer.default().detokenize(tokens) == "a state-of-the-art and/or fix"


def test_handles_and_hashtags_stick_to_the_following_token():
    tokens = ["ping", "@", "ana", "about", "#", "42", "!"]
    assert Detokenizer.default().detokenize(tokens) == "ping @ana about #42!"


def test_rules_come_from_the_instance_table():
    detok = Detokenizer.from_spec("> «\n< »\n")
    tokens = ["«", "Oui", "»", ",", "dit", "-", "il", "."]
    assert detok.detokenize(tokens) == "«Oui» , dit - il ."


def test_empty_sequence_and_leading_tokens():
    detok = Detokenizer.default()
    assert detok.detokenize([]) == ""
    assert detok.detokenize([",", "well"]) == ", well"
    assert detok.detokenize(["(", "(", "x", ")", ")"]) == "((x))"
