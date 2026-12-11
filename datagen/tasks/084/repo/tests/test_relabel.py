import pytest

from scrivener.layers import AnnotationError, SpanLayer

TEXT = "Ada Lovelace met Babbage in London and Paris."


def make_layer():
    layer = SpanLayer("ner", TEXT, ["PER", "LOC", "GPE", "ORG", "MISC"])
    layer.add(0, 12, "PER")    # Ada Lovelace
    layer.add(17, 24, "PER")   # Babbage
    layer.add(28, 34, "LOC")   # London
    layer.add(39, 44, "GPE")   # Paris
    return layer


ORIGINAL_ROWS = [
    (0, 12, "PER", "Ada Lovelace"),
    (17, 24, "PER", "Babbage"),
    (28, 34, "LOC", "London"),
    (39, 44, "GPE", "Paris"),
]


def test_merging_labels_rewrites_spans_and_counts_them():
    layer = make_layer()
    paris = 4
    assert layer.relabel({"LOC": "PLACE", "GPE": "PLACE"}) == {"PLACE": 2}
    assert layer.to_rows() == [
        (0, 12, "PER", "Ada Lovelace"),
        (17, 24, "PER", "Babbage"),
        (28, 34, "PLACE", "London"),
        (39, 44, "PLACE", "Paris"),
    ]
    assert layer[paris].label == "PLACE"


def test_tag_set_follows_the_mapping():
    layer = make_layer()
    layer.relabel({"LOC": "PLACE", "GPE": "PLACE"})
    assert layer.tagset == frozenset({"PER", "ORG", "MISC", "PLACE"})
    layer.add(0, 3, "PLACE")
    with pytest.raises(AnnotationError) as info:
        layer.add(0, 3, "LOC")
    assert info.value.code == "ANN-201"


def test_counts_only_rewritten_spans_and_report_unused_targets():
    layer = make_layer()
    assert layer.relabel({"GPE": "LOC", "ORG": "ORGANIZATION"}) == {"LOC": 1, "ORGANIZATION": 0}
    assert layer.label_counts() == {"LOC": 2, "MISC": 0, "ORGANIZATION": 0, "PER": 2}


def test_unknown_old_label_uses_the_unknown_label_error():
    layer = make_layer()
    with pytest.raises(AnnotationError) as info:
        layer.relabel({"DATE": "TIME"})
    assert info.value.code == "ANN-201"
    assert str(info.value) == "[ANN-201] label 'DATE' is not in the tag set of layer 'ner'"


def test_malformed_new_label_uses_the_tag_name_error():
    layer = make_layer()
    with pytest.raises(AnnotationError) as info:
        layer.relabel({"PER": "Person"})
    assert info.value.code == "ANN-102"
    assert str(info.value) == "[ANN-102] malformed tag name 'Person'"


def test_first_invalid_entry_wins_and_layer_is_untouched():
    layer = make_layer()
    with pytest.raises(AnnotationError) as info:
        layer.relabel({"LOC": "PLACE", "GPE": "CITY-", "DATE": "TIME"})
    assert info.value.code == "ANN-102"
    assert layer.to_rows() == ORIGINAL_ROWS
    assert layer.tagset == frozenset({"PER", "LOC", "GPE", "ORG", "MISC"})


def test_empty_mapping_changes_nothing():
    layer = make_layer()
    assert layer.relabel({}) == {}
    assert layer.to_rows() == ORIGINAL_ROWS
    assert layer.tagset == frozenset({"PER", "LOC", "GPE", "ORG", "MISC"})
