import pytest

from inlay.inline import iter_inline_spans, plain_text
from inlay.registry import SpanRegistry

LINE = "Ada {Lovelace|per} met {Charles Babbage|Per} in {London|loc}."


def summary(spans):
    return [(s.span_id, s.doc_id, s.label, s.start, s.end, s.text) for s in spans]


def test_spans_use_plain_text_offsets_and_registry_ids():
    registry = SpanRegistry()
    spans = list(iter_inline_spans("d1", LINE, registry))
    assert summary(spans) == [
        ("T1", "d1", "PER", 4, 12, "Lovelace"),
        ("T2", "d1", "PER", 17, 32, "Charles Babbage"),
        ("T3", "d1", "LOC", 36, 42, "London"),
    ]
    assert all(plain_text(LINE)[s.start:s.end] == s.text for s in spans)


def test_ids_and_label_counts_continue_across_documents():
    registry = SpanRegistry(prefix="E")
    list(iter_inline_spans("d1", LINE, registry))
    second = list(iter_inline_spans("d2", "{Paris|LOC} is far | very far.", registry))
    assert summary(second) == [("E4", "d2", "LOC", 0, 5, "Paris")]
    assert registry.label_counts == {"PER": 2, "LOC": 2}
    assert len(registry) == 4


def test_spans_are_registered_only_when_consumed():
    registry = SpanRegistry()
    spans = iter_inline_spans("d1", LINE, registry)
    assert len(registry) == 0
    assert next(spans).span_id == "T1"
    assert list(registry.spans) == ["T1"]


def test_adjacent_annotations_get_contiguous_offsets():
    registry = SpanRegistry()
    spans = list(iter_inline_spans("d7", "{New|loc}{York|loc} rocks", registry))
    assert [(s.start, s.end, s.text) for s in spans] == [(0, 3, "New"), (3, 7, "York")]


def test_stray_brace_raises_when_reached():
    registry = SpanRegistry()
    reader = iter_inline_spans("d1", "{Rome|LOC} and {Milan", registry)
    assert next(reader).text == "Rome"
    with pytest.raises(ValueError):
        next(reader)
    with pytest.raises(ValueError):
        list(iter_inline_spans("d2", "50} {Pisa|LOC}", registry))
    assert list(registry.spans) == ["T1"]


def test_line_without_annotations_yields_nothing():
    registry = SpanRegistry()
    assert list(iter_inline_spans("d1", "No names here | at all.", registry)) == []
    assert len(registry) == 0
