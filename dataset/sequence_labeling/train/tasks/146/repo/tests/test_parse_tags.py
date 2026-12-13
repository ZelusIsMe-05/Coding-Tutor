from collections import Counter

from entwine.bio import BioReader, Span


def test_well_formed_tags_give_spans_with_exclusive_end():
    reader = BioReader()
    spans = reader.parse_tags(["B-PER", "I-PER", "O", "B-LOC"])
    assert spans == [Span(0, 2, "PER"), Span(3, 4, "LOC")]
    assert reader.stray_inside == Counter()


def test_consecutive_b_tags_start_separate_spans():
    reader = BioReader()
    spans = reader.parse_tags(["B-LOC", "B-LOC", "I-LOC", "O"])
    assert spans == [Span(0, 1, "LOC"), Span(1, 3, "LOC")]


def test_stray_inside_tag_opens_a_span_and_is_tallied():
    reader = BioReader()
    spans = reader.parse_tags(["O", "I-PER", "I-PER", "O", "I-ORG"])
    assert spans == [Span(1, 3, "PER"), Span(4, 5, "ORG")]
    assert reader.stray_inside == Counter({"PER": 1, "ORG": 1})
    assert reader.repaired_total() == 2


def test_type_change_inside_a_span_is_a_repair():
    reader = BioReader()
    spans = reader.parse_tags(["B-ORG", "I-ORG", "I-PER", "I-PER"])
    assert spans == [Span(0, 2, "ORG"), Span(2, 4, "PER")]
    assert reader.stray_inside == Counter({"PER": 1})


def test_repairs_accumulate_across_calls_until_reset():
    reader = BioReader()
    assert reader.parse_tags(["I-MISC"]) == [Span(0, 1, "MISC")]
    assert reader.parse_tags(["B-PER", "I-PER"]) == [Span(0, 2, "PER")]
    assert reader.parse_tags(["O", "I-MISC", "I-PER"]) == [Span(1, 2, "MISC"), Span(2, 3, "PER")]
    assert reader.stray_inside == Counter({"MISC": 2, "PER": 1})
    assert reader.repaired_total() == 3
    reader.reset()
    assert reader.repaired_total() == 0


def test_empty_sentence_gives_no_spans_and_keeps_the_tally():
    reader = BioReader()
    reader.parse_tags(["I-LOC"])
    assert reader.parse_tags([]) == []
    assert reader.stray_inside == Counter({"LOC": 1})
