import pytest

from bunting.codec import SpanCodec


def make_codec():
    return SpanCodec(["PER", "LOC", "ORG", "WORK-OF-ART"])


def test_spans_are_read_from_well_formed_bio():
    codec = make_codec()
    tags = ["B-PER", "I-PER", "O", "B-LOC"]
    assert codec.extract_spans(tags) == [("PER", 0, 2), ("LOC", 3, 4)]


def test_b_tags_and_label_changes_start_new_spans():
    codec = make_codec()
    tags = ["B-PER", "B-PER", "I-LOC", "I-LOC", "O", "I-ORG"]
    assert codec.extract_spans(tags) == [
        ("PER", 0, 1),
        ("PER", 1, 2),
        ("LOC", 2, 4),
        ("ORG", 5, 6),
    ]


def test_hyphenated_labels_stay_whole():
    codec = make_codec()
    tags = ["O", "B-WORK-OF-ART", "I-WORK-OF-ART", "I-WORK-OF-ART"]
    assert codec.extract_spans(tags) == [("WORK-OF-ART", 1, 4)]


def test_outside_tag_comes_from_the_codec():
    codec = SpanCodec.from_tagset(["_", "B-PER", "I-PER"])
    assert codec.extract_spans(["_", "B-PER", "I-PER", "_", "I-PER"]) == [("PER", 1, 3), ("PER", 4, 5)]
    with pytest.raises(ValueError, match=r"^E101 malformed tag 'O' at position 0$"):
        codec.extract_spans(["O", "B-PER"])


def test_malformed_tag_uses_the_codec_error_message():
    codec = make_codec()
    with pytest.raises(ValueError, match=r"^E101 malformed tag 'PER' at position 2$"):
        codec.extract_spans(["B-PER", "I-PER", "PER"])
    with pytest.raises(ValueError, match=r"^E101 malformed tag 'S-LOC' at position 0$"):
        codec.extract_spans(["S-LOC"])


def test_first_unknown_label_is_reported_with_its_code():
    codec = make_codec()
    with pytest.raises(ValueError, match=r"^E102 unknown label 'DATE' at position 1$"):
        codec.extract_spans(["O", "B-DATE", "I-DATE", "B-MISC"])


def test_sequences_without_entities_give_no_spans():
    codec = make_codec()
    assert codec.extract_spans([]) == []
    assert codec.extract_spans(["O", "O", "O"]) == []
