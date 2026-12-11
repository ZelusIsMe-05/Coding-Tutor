from inkwash.cleaner import PageCleaner

REFERENCE_TEXTS = [
    "Information wants to be free. The information age began.",
    "A well-known author wrote a well-known book. Wellknown is a typo.",
    "McDonald met McDonald. Mcdonald, McDonald, McDonald! Then MacArthur spoke.",
]


def make_cleaner():
    return PageCleaner.from_texts(REFERENCE_TEXTS)


def test_word_known_in_solid_form_is_closed_up():
    assert make_cleaner().mend_hyphenation("The infor-\nmation age") == "The information age"


def test_hyphen_kept_when_lexicon_prefers_the_compound():
    # "wellknown" was seen once, but "well-known" twice.
    assert make_cleaner().mend_hyphenation("a well-\nknown author") == "a well-known author"


def test_word_unseen_in_both_spellings_is_closed_up():
    assert make_cleaner().mend_hyphenation("a cross-\nover hit") == "a crossover hit"


def test_capitalized_tail_keeps_hyphen_without_strong_evidence():
    text = "the Anglo-\nSaxon chronicle and General Mac-\nArthur"
    assert make_cleaner().mend_hyphenation(text) == "the Anglo-Saxon chronicle and General Mac-Arthur"


def test_strong_evidence_outweighs_the_capital_penalty():
    assert make_cleaner().mend_hyphenation("Old Mc-\nDonald had a farm") == "Old McDonald had a farm"


def test_spaces_around_the_break_are_absorbed_and_other_text_is_untouched():
    text = "infor-  \n   mation\nkeeps self-made words-\n\nsee pages 10-\n12 and 3-\nfold"
    expected = "information\nkeeps self-made words-\n\nsee pages 10-\n12 and 3-\nfold"
    assert make_cleaner().mend_hyphenation(text) == expected


def test_every_break_in_a_page_is_decided_separately():
    text = "The infor-\nmation on well-\nknown cross-\nover hits by Anglo-\nSaxon bands"
    expected = "The information on well-known crossover hits by Anglo-Saxon bands"
    assert make_cleaner().mend_hyphenation(text) == expected
