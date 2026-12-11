import pytest

from annotary.corpus import Document
from annotary.spans import Span
from annotary.tagsets import UnknownTag

TEXT = "Ada Lovelace met Charles Babbage in London ."
TOKENS = [(0, 3), (4, 12), (13, 16), (17, 24), (25, 32), (33, 35), (36, 42), (43, 44)]


def tagged(*tags):
    return [(start, end, tag) for (start, end), tag in zip(TOKENS, tags)]


def test_bio_runs_become_spans_with_canonical_labels():
    doc = Document("d1", TEXT)
    added = doc.import_bio("ner", tagged("B-PER", "I-PER", "O", "B-PER", "I-PER", "O", "B-LOC", "O"))
    assert added == [Span(0, 12, "person"), Span(17, 32, "person"), Span(36, 42, "location")]
    assert doc.layer("ner") == added


def test_codes_resolve_through_the_documents_tagset_alias():
    doc = Document("d2", TEXT, tagset="ONTO")
    added = doc.import_bio("ner", tagged("B-PERSON", "I-PERSON", "O", "O", "O", "O", "B-GPE", "O"))
    assert added == [Span(0, 12, "person"), Span(36, 42, "location")]


def test_b_tag_or_label_change_starts_a_new_span():
    doc = Document("d3", TEXT)
    added = doc.import_bio("ner", tagged("B-PER", "B-PER", "O", "B-PER", "I-ORG", "O", "I-LOC", "O"))
    assert added == [
        Span(0, 3, "person"),
        Span(4, 12, "person"),
        Span(17, 24, "person"),
        Span(25, 32, "organization"),
        Span(36, 42, "location"),
    ]


def test_layer_keeps_span_order_with_longer_spans_first():
    doc = Document("d4", TEXT)
    doc.add_span("ner", 0, 12, "misc")
    added = doc.import_bio("ner", tagged("B-PER", "O", "O", "O", "O", "O", "B-LOC", "O"))
    assert added == [Span(0, 3, "person"), Span(36, 42, "location")]
    assert doc.layer("ner") == [Span(0, 12, "misc"), Span(0, 3, "person"), Span(36, 42, "location")]


def test_reimporting_the_same_tags_adds_nothing():
    doc = Document("d5", TEXT)
    tags = tagged("B-PER", "I-PER", "O", "O", "O", "O", "B-LOC", "O")
    doc.import_bio("ner", tags)
    assert doc.import_bio("ner", tags) == []
    assert doc.layer("ner") == [Span(0, 12, "person"), Span(36, 42, "location")]


def test_unknown_code_raises_the_tagsets_error():
    doc = Document("d6", TEXT)
    with pytest.raises(UnknownTag):
        doc.import_bio("ner", tagged("B-PERSON", "O", "O", "O", "O", "O", "O", "O"))


def test_token_beyond_the_text_is_rejected():
    doc = Document("d7", "Ada")
    with pytest.raises(ValueError):
        doc.import_bio("ner", [(0, 3, "B-PER"), (4, 12, "I-PER")])
