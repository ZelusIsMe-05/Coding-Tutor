from segmento.sentences import split_sentences


def test_terminal_punctuation_ends_sentences_with_closing_quotes():
    text = 'He said "Stop!" Then he left. Did she? Yes.'
    assert split_sentences(text) == ['He said "Stop!"', "Then he left.", "Did she?", "Yes."]


def test_known_abbreviations_do_not_end_sentences():
    text = "See Fig. 2 and approx. 40 samples, e.g. from Dr. Ruiz. Results follow."
    assert split_sentences(text) == [
        "See Fig. 2 and approx. 40 samples, e.g. from Dr. Ruiz.",
        "Results follow.",
    ]


def test_etc_can_close_a_sentence():
    text = "We sell pens, inks, etc. New stock arrives Monday."
    assert split_sentences(text) == ["We sell pens, inks, etc.", "New stock arrives Monday."]


def test_decimals_and_lowercase_continuations_do_not_split():
    text = "Version 2.5 is out... and it is fast! Try it."
    assert split_sentences(text) == ["Version 2.5 is out... and it is fast!", "Try it."]


def test_paragraph_break_ends_a_sentence_without_punctuation():
    text = "Introduction\n \nThe model is small. It runs fast"
    assert split_sentences(text) == ["Introduction", "The model is small.", "It runs fast"]


def test_line_end_hyphenation_is_mended_before_splitting():
    text = "The tok-\nenizer splits Jean-\nPaul's notes.\nIt is fast."
    assert split_sentences(text) == ["The tokenizer splits Jean-Paul's notes.", "It is fast."]


def test_typographic_punctuation_is_normalized():
    text = "“Wait…” she said. “Now?” Yes."
    assert split_sentences(text) == ['"Wait..." she said.', '"Now?"', "Yes."]


def test_text_without_visible_content_gives_no_sentences():
    assert split_sentences("​ \n\n ﻿\t") == []
    assert split_sentences("") == []
