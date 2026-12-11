import pytest

from markwell.layer import SpanLayer

NER_TAGS = ["ORG", "LOC", "GPE", "PER"]


def test_single_span_is_wrapped_with_its_label():
    layer = SpanLayer("ner", NER_TAGS)
    layer.add(0, 12, "PER")
    assert layer.markup("Ada Lovelace wrote notes.") == "[PER Ada Lovelace] wrote notes."


def test_longer_span_at_same_start_is_the_outer_one():
    layer = SpanLayer("ner", NER_TAGS)
    layer.add(0, 8, "LOC")
    layer.add(0, 14, "ORG")
    assert layer.markup("New York Times reporters") == "[ORG [LOC New York] Times] reporters"


def test_identical_extents_are_nested_in_tag_set_order():
    layer = SpanLayer("ner", NER_TAGS)
    layer.add(0, 10, "GPE")
    layer.add(0, 10, "PER")
    layer.add(0, 10, "LOC")
    assert layer.markup("Washington signed it.") == "[LOC [GPE [PER Washington]]] signed it."


def test_adjacent_spans_close_before_the_next_one_opens():
    layer = SpanLayer("morph", ["WORD", "PREFIX", "ROOT", "SUFFIX"])
    with layer.batch():
        layer.add(7, 11, "SUFFIX")
        layer.add(0, 11, "WORD")
        layer.add(2, 7, "ROOT")
        layer.add(0, 2, "PREFIX")
    assert layer.markup("unhappiness") == "[WORD [PREFIX un][ROOT happi][SUFFIX ness]]"


def test_layer_read_from_standoff_renders_inner_ties_by_tag_set():
    lines = ["T1\tGPE 12 18", "T2\tORG 4 18", "T3\tLOC 12 18"]
    layer = SpanLayer.from_standoff("ner", NER_TAGS, lines)
    assert layer.markup("the Bank of Berlin opened") == "the [ORG Bank of [LOC [GPE Berlin]]] opened"


def test_layer_without_spans_returns_text_unchanged():
    layer = SpanLayer("ner", NER_TAGS)
    assert layer.markup("Nothing to see here.") == "Nothing to see here."


def test_span_beyond_end_of_text_is_rejected():
    layer = SpanLayer("ner", NER_TAGS)
    layer.add(0, 30, "PER")
    with pytest.raises(ValueError):
        layer.markup("too short")
