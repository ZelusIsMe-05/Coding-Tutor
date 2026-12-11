import pytest

from spanner.markup import LabeledSentence
from spanner.scheme import TagSchemeError


def test_entities_are_wrapped_in_square_markup():
    sentence = LabeledSentence(
        ["Ada", "Lovelace", "met", "Charles", "Babbage", "in", "London", "."],
        ["B-PER", "I-PER", "O", "B-PER", "I-PER", "O", "B-LOC", "O"],
    )
    assert sentence.bracketed() == "[Ada Lovelace|PER] met [Charles Babbage|PER] in [London|LOC]."


def test_legacy_labels_are_folded_and_clitics_attach():
    sentence = LabeledSentence(
        ["Marie", "Curie", "'s", "lab", "moved", "to", "Paris"],
        ["B-PERSON", "I-PER", "O", "O", "O", "O", "B-GPE"],
    )
    assert sentence.bracketed() == "[Marie Curie|PER]'s lab moved to [Paris|LOC]"


def test_xml_style_detokenizes_inside_and_outside_entities():
    sentence = LabeledSentence(
        ["Shares", "of", "Acme", "Corp", ".", "rose", "5", "%", "(", "again", ")"],
        ["O", "O", "B-ORG", "I-ORG", "I-ORG", "O", "O", "O", "O", "O", "O"],
    )
    assert sentence.bracketed(style="xml") == "Shares of <ORG>Acme Corp.</ORG> rose 5% (again)"


def test_adjacent_beginnings_are_separate_entities():
    sentence = LabeledSentence(["Paris", "Berlin", "Rome"], ["B-LOC", "B-LOC", "I-LOC"])
    assert sentence.bracketed() == "[Paris|LOC] [Berlin Rome|LOC]"


def test_inside_tag_that_continues_nothing_reports_code_and_position():
    orphan = LabeledSentence(["Ada", "met", "Babbage"], ["B-PER", "O", "I-PER"])
    with pytest.raises(TagSchemeError) as caught:
        orphan.bracketed()
    assert (caught.value.code, caught.value.index) == ("E102", 2)
    assert str(caught.value) == "E102 at token 2: I-PER does not continue an entity"

    switched = LabeledSentence(["Ada", "London"], ["B-PER", "I-LOC"])
    with pytest.raises(TagSchemeError) as caught:
        switched.bracketed()
    assert (caught.value.code, caught.value.index) == ("E102", 1)


def test_malformed_tag_reports_code_and_message():
    sentence = LabeledSentence(["Ada", "Lovelace"], ["B-PER", "I_PER"])
    with pytest.raises(TagSchemeError) as caught:
        sentence.bracketed()
    assert caught.value.code == "E101"
    assert str(caught.value) == "E101 at token 1: malformed tag 'I_PER'"


def test_unknown_style_raises_key_error():
    sentence = LabeledSentence(["Ada"], ["B-PER"])
    with pytest.raises(KeyError):
        sentence.bracketed(style="html")
