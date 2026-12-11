import pytest

from postmark.corpus import FlatCorpus
from postmark.diagnose import TagError, tag_errors


def make_corpus():
    corpus = FlatCorpus()
    corpus.add_sentence([("The", "DET"), ("dog", "NOUN"), ("barks", "VERB")])
    corpus.add_sentence([("She", "PRON"), ("can", "AUX"), ("swim", "VERB"), (".", "PUNCT")])
    corpus.add_sentence([("Run", "VERB"), ("!", "PUNCT")])
    return corpus


GOLD = ["DET", "NOUN", "VERB", "PRON", "AUX", "VERB", "PUNCT", "VERB", "PUNCT"]


def test_mismatches_are_located_by_sentence_and_position():
    predicted = ["DET", "NOUN", "NOUN", "PRON", "VERB", "VERB", "PUNCT", "NOUN", "PUNCT"]
    assert tag_errors(make_corpus(), predicted) == [
        TagError(sentence=0, position=2, word="barks", gold="VERB", predicted="NOUN"),
        TagError(sentence=1, position=1, word="can", gold="AUX", predicted="VERB"),
        TagError(sentence=2, position=0, word="Run", gold="VERB", predicted="NOUN"),
    ]


def test_tokens_on_both_sides_of_a_sentence_boundary():
    predicted = list(GOLD)
    predicted[2] = "ADJ"    # last token of sentence 0
    predicted[3] = "DET"    # first token of sentence 1
    predicted[6] = "SYM"    # last token of sentence 1
    errors = tag_errors(make_corpus(), predicted)
    assert [(e.sentence, e.position, e.word) for e in errors] == [(0, 2, "barks"), (1, 0, "She"), (1, 3, ".")]


def test_gold_tags_are_decoded_to_upos_strings():
    corpus = FlatCorpus.from_conll(
        ["Look\tVERB", "up\tADP", "", "Cats\tNOUN", "and\tCCONJ", "dogs\tNOUN", ""]
    )
    errors = tag_errors(corpus, ["VERB", "ADV", "NOUN", "ADP", "NOUN"])
    assert [(e.gold, e.predicted) for e in errors] == [("ADP", "ADV"), ("CCONJ", "ADP")]
    assert errors[1].sentence == 1 and errors[1].position == 1


def test_perfect_tagging_gives_no_errors():
    assert tag_errors(make_corpus(), list(GOLD)) == []


def test_wrong_number_of_tags_is_rejected():
    with pytest.raises(ValueError):
        tag_errors(make_corpus(), GOLD[:-1])
