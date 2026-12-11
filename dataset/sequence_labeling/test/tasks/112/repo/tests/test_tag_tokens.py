from tagsmith.baseline import TagLexicon, tag_tokens

TRAINING = [
    [("The", "DET"), ("light", "ADJ"), ("rain", "NOUN"), ("stopped", "VERB")],
    [("Turn", "VERB"), ("the", "DET"), ("light", "NOUN"), ("off", "ADP")],
    [("She", "PRON"), ("came", "VERB"), ("back", "ADV"), ("late", "ADV")],
    [("My", "PRON"), ("back", "NOUN"), ("hurts", "VERB")],
    [("a", "DET"), ("light", "ADJ"), ("meal", "NOUN")],
    [("the", "DET"), ("light", "NOUN"), ("faded", "VERB")],
    [("a", "DET"), ("late", "ADJ"), ("train", "NOUN")],
    [("we", "PRON"), ("arrived", "VERB"), ("late", "ADV")],
]


def make_lexicon():
    lexicon = TagLexicon()
    lexicon.train(TRAINING)
    return lexicon


def test_known_words_get_their_most_frequent_tag():
    lexicon = make_lexicon()
    assert tag_tokens(lexicon, ["she", "came", "late"]) == ["PRON", "VERB", "ADV"]


def test_lookup_ignores_capitalization():
    lexicon = make_lexicon()
    assert tag_tokens(lexicon, ["The", "rain", "STOPPED"]) == ["DET", "NOUN", "VERB"]
    assert lexicon.unknown_report() == []


def test_equally_frequent_tags_follow_the_tagset_order():
    lexicon = make_lexicon()
    assert tag_tokens(lexicon, ["the", "light", "came", "back"]) == ["DET", "NOUN", "VERB", "NOUN"]


def test_unknown_words_are_guessed_from_their_form():
    lexicon = make_lexicon()
    tokens = ["Zorblat", "glimmering", "3,500", "?", "snarf", "hopefully"]
    assert tag_tokens(lexicon, tokens) == ["PROPN", "VERB", "NUM", "PUNCT", "NOUN", "ADV"]


def test_unknown_tokens_are_tallied_as_written():
    lexicon = make_lexicon()
    tag_tokens(lexicon, ["Zorblat", "met", "zorblat"])
    tag_tokens(lexicon, ["Zorblat", "late"])
    assert lexicon.unknown_report() == [("Zorblat", 2), ("met", 1), ("zorblat", 1)]


def test_tagging_never_adds_words_to_the_lexicon():
    lexicon = make_lexicon()
    tag_tokens(lexicon, ["snarf"])
    assert "snarf" not in lexicon
    assert tag_tokens(lexicon, ["snarf"]) == ["NOUN"]
    assert lexicon.unknown_report() == [("snarf", 2)]


def test_empty_sentence_gives_no_tags():
    lexicon = make_lexicon()
    assert tag_tokens(lexicon, []) == []
    assert lexicon.unknown_report() == []
