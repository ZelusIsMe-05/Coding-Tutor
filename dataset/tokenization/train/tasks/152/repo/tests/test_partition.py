import pytest

from fencepost.tokens import CutError, OffsetTokenizer, Token

TEXT = "We won't stop. Call me at 9! Bye."


def make_tokens():
    tokenizer = OffsetTokenizer()
    return tokenizer, tokenizer.scan(TEXT)


def texts(groups):
    return [[token.text for token in group] for group in groups]


def test_cuts_in_gaps_split_the_stream():
    tokenizer, tokens = make_tokens()
    groups = tokenizer.partition(tokens, [14, 28])
    assert texts(groups) == [["We", "won't", "stop", "."], ["Call", "me", "at", "9", "!"], ["Bye", "."]]
    assert groups[1][0] == Token("Call", 15, 19)


def test_token_starting_at_the_cut_opens_the_next_group():
    tokenizer, tokens = make_tokens()
    groups = tokenizer.partition(tokens, [13])
    assert texts(groups) == [["We", "won't", "stop"], [".", "Call", "me", "at", "9", "!", "Bye", "."]]


def test_cuts_in_the_same_gap_make_no_empty_group():
    tokenizer, tokens = make_tokens()
    groups = tokenizer.partition(tokens, [14, 15])
    assert texts(groups) == [["We", "won't", "stop", "."], ["Call", "me", "at", "9", "!", "Bye", "."]]


def test_unordered_or_repeated_cuts_report_the_order_code():
    tokenizer, tokens = make_tokens()
    with pytest.raises(CutError) as err:
        tokenizer.partition(tokens, [28, 14])
    assert err.value.code == "TK201"
    with pytest.raises(CutError) as err:
        tokenizer.partition(tokens, [14, 14])
    assert err.value.code == "TK201"


def test_cut_outside_the_tokens_reports_the_range_code():
    tokenizer, tokens = make_tokens()
    for cut in (0, 33, 40):
        with pytest.raises(CutError) as err:
            tokenizer.partition(tokens, [cut])
        assert err.value.code == "TK202"
    with pytest.raises(CutError) as err:
        tokenizer.partition([], [3])
    assert err.value.code == "TK202"


def test_cut_inside_a_token_reports_the_split_code():
    tokenizer, tokens = make_tokens()
    with pytest.raises(CutError) as err:
        tokenizer.partition(tokens, [14, 16])
    assert err.value.code == "TK203"
    assert "Call" in str(err.value)


def test_no_cuts_keeps_one_group_and_no_tokens_give_nothing():
    tokenizer, tokens = make_tokens()
    assert tokenizer.partition(tokens, []) == [tokens]
    assert tokenizer.partition([], []) == []
