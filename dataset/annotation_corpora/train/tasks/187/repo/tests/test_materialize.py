import json

import pytest

from marginalia.readers import JsonLayerReader, TsvLayerReader

NORDIC = "Zoë met Åsa in Malmö."   # "Zoë met Åsa in Malmö."
GRAZ = "Ödön left Graz for ACME."        # "Ödön left Graz for ACME."


def test_byte_offsets_become_character_spans():
    reader = TsvLayerReader(NORDIC, ["PER\t0\t4", "PER\t9\t13", "LOC\t17\t23"])
    assert reader.materialize() == [
        (0, 3, "person", "Zoë"),
        (8, 11, "person", "Åsa"),
        (15, 20, "place", "Malmö"),
    ]


def test_tags_are_mapped_to_canonical_labels_and_unknown_tags_dropped():
    payload = json.dumps([
        {"tag": "ORG", "begin": 21, "end": 25},
        {"tag": "PER", "begin": 0, "end": 6},
        {"tag": "GPE", "begin": 12, "end": 16},
        {"tag": "TIME", "begin": 7, "end": 11},
    ])
    reader = JsonLayerReader(GRAZ, payload)
    assert reader.materialize() == [
        (0, 4, "person", "Ödön"),
        (10, 14, "place", "Graz"),
        (19, 23, "organization", "ACME"),
    ]


def test_keep_selects_canonical_labels_not_raw_tags():
    reader = TsvLayerReader(NORDIC, ["PER\t0\t4", "PER\t9\t13", "LOC\t17\t23"])
    assert reader.materialize(keep=["place"]) == [(15, 20, "place", "Malmö")]
    assert reader.materialize(keep=["LOC"]) == []


def test_tag_set_given_to_the_reader_is_used():
    lines = ["PER\t0\t4", "LOC\t17\t23"]
    reader = TsvLayerReader(NORDIC, lines, tagset={"PER": "human"})
    assert reader.materialize() == [(0, 3, "human", "Zoë")]


def test_spans_sort_by_start_then_end_then_label():
    lines = ["ORG\t9\t23", "PER\t9\t13", "MISC\t9\t13"]
    reader = TsvLayerReader(NORDIC, lines)
    assert reader.materialize() == [
        (8, 11, "other", "Åsa"),
        (8, 11, "person", "Åsa"),
        (8, 20, "organization", "Åsa in Malmö"),
    ]


def test_span_ending_before_its_start_is_rejected():
    reader = TsvLayerReader(NORDIC, ["PER\t13\t9"])
    with pytest.raises(ValueError):
        reader.materialize()


def test_offset_inside_a_character_is_rejected():
    reader = TsvLayerReader(NORDIC, ["PER\t0\t3"])
    with pytest.raises(ValueError):
        reader.materialize()
