import pytest

from spanbank.gazetteer import harvest_gazetteer
from spanbank.readers import MemoryReader, StandoffReader
from spanbank.tagset import TagSet


def make_tagset():
    return TagSet(["PER", "ORG", "LOC"], aliases={"PERSON": "PER", "ORGANIZATION": "ORG"})


def mark(reader, doc_id, annotator, piece, label):
    text = reader.text(doc_id)
    start = text.index(piece)
    reader.annotate(doc_id, annotator, start, start + len(piece), label)


def make_reader():
    reader = MemoryReader()
    reader.add_document("d1", "Ada Lovelace wrote to Charles\nBabbage from London.")
    reader.add_document("d2", "Babbage visited London and Paris.")
    mark(reader, "d1", "ann1", "Ada Lovelace", "PER")
    mark(reader, "d1", "ann1", "Charles\nBabbage", "person")
    mark(reader, "d1", "ann1", "London", "LOC.city")
    mark(reader, "d1", "ann2", "Ada Lovelace", "PER")
    mark(reader, "d1", "ann2", "London", "LOC")
    mark(reader, "d1", "ann2", "Babbage", "PER")
    mark(reader, "d2", "ann1", "Babbage", "PER")
    mark(reader, "d2", "ann1", "London", "LOC")
    mark(reader, "d2", "ann1", "Paris", "GPE")
    mark(reader, "d2", "ann2", "Paris", "loc")
    return reader


def test_forms_are_counted_per_canonical_tag():
    gazetteer = harvest_gazetteer(make_reader(), make_tagset())
    assert gazetteer == {
        "PER": [("Babbage", 2), ("Ada Lovelace", 1), ("Charles Babbage", 1)],
        "LOC": [("London", 2), ("Paris", 1)],
    }


def test_min_count_drops_rare_forms_and_empty_tags():
    reader = make_reader()
    assert harvest_gazetteer(reader, make_tagset(), min_count=2) == {
        "PER": [("Babbage", 2)],
        "LOC": [("London", 2)],
    }
    assert harvest_gazetteer(reader, make_tagset(), min_count=3) == {}


def test_quotes_and_line_breaks_are_normalized_and_agreeing_annotators_count_once():
    reader = MemoryReader()
    reader.add_document("d3", 'The firm "Acme\n  Works" hired Ada.')
    mark(reader, "d3", "ann1", '"Acme\n  Works"', "ORGANIZATION")
    mark(reader, "d3", "ann2", '"Acme\n  Works"', "org")
    mark(reader, "d3", "ann1", "Ada", "Person")
    assert harvest_gazetteer(reader, make_tagset()) == {
        "ORG": [("Acme Works", 1)],
        "PER": [("Ada", 1)],
    }


def test_same_span_with_different_tags_counts_for_each_tag():
    reader = MemoryReader()
    reader.add_document("d4", "Lunch at Paris then a walk to Paris.")
    mark(reader, "d4", "ann1", "Paris", "ORG")
    mark(reader, "d4", "ann2", "Paris", "LOC.city")
    assert harvest_gazetteer(reader, make_tagset()) == {
        "ORG": [("Paris", 1)],
        "LOC": [("Paris", 1)],
    }


def test_labels_outside_the_tagset_are_ignored():
    reader = MemoryReader()
    reader.add_document("d5", "Paris thanked Babbage in London.")
    mark(reader, "d5", "ann1", "Paris", "GPE")
    mark(reader, "d5", "ann1", "Babbage", "MISC")
    mark(reader, "d5", "ann1", "London", "LOC")
    assert harvest_gazetteer(reader, make_tagset()) == {"LOC": [("London", 1)]}


def test_works_with_any_corpus_reader():
    reader = StandoffReader("ann1")
    reader.load(
        "s1",
        "Ada met Babbage in London.",
        "T1\tPERSON 0 3\tAda\n"
        "T2\tPER 8 15\tBabbage\n"
        "T3\tLOC 19 25\tLondon\n"
        "R1\tMeets Arg1:T1 Arg2:T2\n"
        "#1\tAnnotatorNotes T1\tfirst mention\n",
    )
    reader.load("s2", "Babbage wrote back.", "T1\tPER 0 7\tBabbage\n")
    assert harvest_gazetteer(reader, make_tagset()) == {
        "PER": [("Babbage", 2), ("Ada", 1)],
        "LOC": [("London", 1)],
    }


def test_min_count_below_one_is_rejected():
    with pytest.raises(ValueError):
        harvest_gazetteer(make_reader(), make_tagset(), min_count=0)
