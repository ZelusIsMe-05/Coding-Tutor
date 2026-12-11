import json

import pytest

from tagloom.corpus import SpanCorpus, UnknownLabel

TEXT = "Ada Lovelace met Charles Babbage in London."
NOTE = "Babbage wrote to Ada."


def make_corpus():
    corpus = SpanCorpus(["PERSON", "ORG", "LOC"], aliases={"per": "PERSON", "gpe": "LOC"})
    corpus.add_document("d1", TEXT)
    corpus.add_document("d2", NOTE)
    return corpus


def doc(doc_id, text, *spans):
    return {
        "id": doc_id,
        "text": text,
        "spans": [
            {"start": start, "end": end, "label": label, "annotator": annotator}
            for start, end, label, annotator in spans
        ],
    }


def payload(*documents, fmt=SpanCorpus.FORMAT):
    return json.dumps({"format": fmt, "documents": list(documents)})


def test_spans_are_stored_in_canonical_order():
    corpus = make_corpus()
    added = corpus.merge_json(payload(doc(
        "d1", TEXT,
        (36, 42, "LOC", "kim"),
        (0, 3, "PERSON", "lee"),
        (17, 32, "PERSON", "kim"),
        (36, 42, "ORG", "lee"),
        (0, 12, "PERSON", "kim"),
    )))
    assert added == 5
    assert corpus.spans("d1") == [
        (0, 12, "PERSON", "kim"),
        (0, 3, "PERSON", "lee"),
        (17, 32, "PERSON", "kim"),
        (36, 42, "ORG", "lee"),
        (36, 42, "LOC", "kim"),
    ]


def test_labels_are_resolved_through_aliases_and_case():
    corpus = make_corpus()
    corpus.merge_json(payload(doc(
        "d1", TEXT,
        (36, 42, "Gpe", "lee"),
        (0, 12, "per", "lee"),
        (17, 32, " org ", "lee"),
    )))
    assert corpus.spans("d1") == [
        (0, 12, "PERSON", "lee"),
        (17, 32, "ORG", "lee"),
        (36, 42, "LOC", "lee"),
    ]


def test_duplicates_are_added_once_and_new_spans_interleave():
    corpus = make_corpus()
    first = payload(doc("d1", TEXT, (0, 12, "PERSON", "kim"), (36, 42, "LOC", "kim")))
    assert corpus.merge_json(first) == 2
    assert corpus.merge_json(first) == 0
    second = payload(doc(
        "d1", TEXT,
        (17, 32, "per", "kim"),
        (17, 32, "PERSON", "kim"),
        (36, 42, "loc", "kim"),
        (0, 3, "PERSON", "lee"),
    ))
    assert corpus.merge_json(second) == 2
    assert corpus.spans("d1") == [
        (0, 12, "PERSON", "kim"),
        (0, 3, "PERSON", "lee"),
        (17, 32, "PERSON", "kim"),
        (36, 42, "LOC", "kim"),
    ]


def test_unknown_label_rejects_the_whole_payload():
    corpus = make_corpus()
    bad = payload(
        doc("d1", TEXT, (0, 12, "PERSON", "kim")),
        doc("d2", NOTE, (0, 7, "PERSON", "kim"), (17, 20, "DATE", "kim")),
    )
    with pytest.raises(UnknownLabel):
        corpus.merge_json(bad)
    assert corpus.spans("d1") == []
    assert corpus.spans("d2") == []


def test_foreign_or_missing_format_is_rejected():
    corpus = make_corpus()
    with pytest.raises(ValueError):
        corpus.merge_json(payload(doc("d1", TEXT, (0, 3, "PERSON", "kim")), fmt="tagloom-spans/1"))
    with pytest.raises(ValueError):
        corpus.merge_json(json.dumps({"documents": [doc("d1", TEXT, (0, 3, "PERSON", "kim"))]}))
    assert corpus.spans("d1") == []


def test_documents_must_exist_with_the_same_text():
    corpus = make_corpus()
    with pytest.raises(KeyError):
        corpus.merge_json(payload(doc("d9", TEXT, (0, 3, "PERSON", "kim"))))
    with pytest.raises(ValueError):
        corpus.merge_json(payload(doc("d1", TEXT.lower(), (0, 3, "PERSON", "kim"))))
    assert corpus.spans("d1") == []


def test_offsets_must_lie_inside_the_text():
    corpus = make_corpus()
    for start, end in [(36, 44), (5, 5), (-1, 3)]:
        with pytest.raises(ValueError):
            corpus.merge_json(payload(doc("d1", TEXT, (start, end, "LOC", "kim"))))
    assert corpus.spans("d1") == []


def test_export_of_another_copy_merges_back():
    source = make_corpus()
    source.merge_json(payload(doc("d1", TEXT, (36, 42, "gpe", "kim"), (0, 12, "per", "kim"))))
    target = make_corpus()
    assert target.merge_json(source.dumps()) == 2
    assert target.spans("d1") == source.spans("d1") == [
        (0, 12, "PERSON", "kim"),
        (36, 42, "LOC", "kim"),
    ]
