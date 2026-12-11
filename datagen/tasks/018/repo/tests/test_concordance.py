import pytest

from kwicly.concordance import KwicLine, TaggedCorpus, concordance

LINES = [
    "The/DT cat/NN sat/VBD ,/, purring/VBG ./.",
    "Rex/NNP chased/VBD her/PRP$ cats/NNS ./.",
    "She/PRP saw/VBD the/DT cat/NN and/CC smiled/VBD ./.",
]


def make_corpus():
    return TaggedCorpus.from_lines(LINES)


def test_word_and_tag_query_builds_context_lines():
    lines = concordance(make_corpus(), "cat/NN", window=2)
    assert lines == [
        KwicLine(0, "The", "cat", "sat,"),
        KwicLine(2, "saw the", "cat", "and smiled"),
    ]


def test_punctuation_is_glued_to_the_previous_word():
    corpus = make_corpus()
    assert concordance(corpus, "sat", window=3) == [KwicLine(0, "The cat", "sat", ", purring.")]
    assert concordance(corpus, "chased", window=3) == [KwicLine(1, "Rex", "chased", "her cats.")]


def test_tags_are_compared_as_coarse_classes():
    corpus = make_corpus()
    assert concordance(corpus, "*/NOUN", window=1) == [
        KwicLine(0, "The", "cat", "sat"),
        KwicLine(1, "her", "cats", "."),
        KwicLine(2, "the", "cat", "and"),
    ]
    assert concordance(corpus, "*/DET", window=0) == [
        KwicLine(0, "", "The", ""),
        KwicLine(1, "", "her", ""),
        KwicLine(2, "", "the", ""),
    ]


def test_word_matches_ignore_case_but_keep_corpus_spelling():
    lines = concordance(make_corpus(), "THE", window=1)
    assert lines == [KwicLine(0, "", "The", "cat"), KwicLine(2, "saw", "the", "cat")]


def test_hits_are_recorded_under_the_parsed_query():
    corpus = make_corpus()
    concordance(corpus, "Cat/NN")
    concordance(corpus, "cat/NNS")
    concordance(corpus, "dog")
    concordance(corpus, "*/PROPN")
    assert corpus.query_report() == [("cat/NOUN", 4), ("*/PROPN", 1), ("dog/*", 0)]


def test_statistics_accumulate_across_calls():
    corpus = make_corpus()
    first = concordance(corpus, "*/VERB", window=1)
    concordance(corpus, "*/VBD", window=1)
    assert len(first) == 5
    assert corpus.query_report() == [("*/VERB", 10)]


def test_negative_window_is_rejected():
    with pytest.raises(ValueError):
        concordance(make_corpus(), "cat", window=-1)
