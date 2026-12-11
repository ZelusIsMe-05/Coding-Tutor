import pytest

from stratum.align import anchor_spans
from stratum.errors import MisalignedSpan, UnknownLabel, UnknownTagSet
from stratum.tagsets import Tag
from stratum.text import token_offsets

TEXT = "Ada Lovelace met Charles Babbage in London ."
# tokens: Ada(0,3) Lovelace(4,12) met(13,16) Charles(17,24) Babbage(25,32) in(33,35) London(36,42) .(43,44)
OFFSETS = token_offsets(TEXT)


def triples(spans):
    return [(span.start, span.stop, span.tag.code) for span in spans]


def test_exact_spans_map_to_token_ranges():
    spans = anchor_spans(OFFSETS, [(0, 12, "PER"), (17, 32, "PER"), (36, 42, "LOC")], "ner-core")
    assert triples(spans) == [(0, 2, "PER"), (3, 5, "PER"), (6, 7, "LOC")]


def test_aliases_and_case_resolve_through_the_named_tag_set():
    spans = anchor_spans(OFFSETS, [(36, 42, "gpe"), (0, 12, "Person")], " NER-Core")
    assert [(span.start, span.stop) for span in spans] == [(0, 2), (6, 7)]
    assert spans[0].tag == Tag("PER", "person")
    assert spans[1].tag == Tag("LOC", "location")


def test_boundaries_one_character_off_are_snapped():
    # " Lovelace " and " Charles Babbage " were selected with the surrounding spaces
    spans = anchor_spans(OFFSETS, [(3, 13, "PER"), (16, 33, "PER")], "ner-core")
    assert triples(spans) == [(1, 2, "PER"), (3, 5, "PER")]


def test_unsnappable_or_empty_spans_raise_misaligned_span():
    # "Lovela" ends two characters before the end of "Lovelace"
    with pytest.raises(MisalignedSpan):
        anchor_spans(OFFSETS, [(4, 10, "PER")], "ner-core")
    # the single space between "Lovelace" and "met" covers no token
    with pytest.raises(MisalignedSpan):
        anchor_spans(OFFSETS, [(12, 13, "PER")], "ner-core")


def test_unknown_label_raises_the_registry_error():
    with pytest.raises(UnknownLabel):
        anchor_spans(OFFSETS, [(0, 12, "ANIMAL")], "ner-core")


def test_unknown_tag_set_raises_the_registry_error():
    with pytest.raises(UnknownTagSet):
        anchor_spans(OFFSETS, [(0, 12, "PER")], "pos-universal")


def test_results_are_ordered_by_start_then_stop():
    spans = anchor_spans(OFFSETS, [(36, 42, "LOC"), (17, 32, "PER"), (17, 24, "MISC")], "ner-core")
    assert triples(spans) == [(3, 4, "MISC"), (3, 5, "PER"), (6, 7, "LOC")]


def test_codes_resolve_in_another_registered_tag_set():
    spans = anchor_spans(OFFSETS, [(17, 32, "np"), (13, 16, "verb_phrase")], "chunk-lite")
    assert triples(spans) == [(2, 3, "VP"), (3, 5, "NP")]
    assert spans[0].tag.description == "verb phrase"
