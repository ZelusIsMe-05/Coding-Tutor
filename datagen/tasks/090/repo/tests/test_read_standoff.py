from corpuscle.readers import load, read_standoff
from corpuscle.spans import Span

TEXT = "Alice met Bob in Paris."
TAGS = {"PER", "LOC", "ORG"}


def test_valid_annotations_become_spans_sorted_by_position():
    lines = [
        "T2\tLOC 17 22\tParis",
        "T1\tPER 0 5\tAlice",
        "T3\tPER 10 13\tBob",
    ]
    spans, problems = read_standoff(TEXT, lines, TAGS)
    assert spans == [
        Span(0, 5, "PER", "T1"),
        Span(10, 13, "PER", "T3"),
        Span(17, 22, "LOC", "T2"),
    ]
    assert problems == []


def test_each_failed_check_is_reported_with_its_error_code():
    lines = [
        "T1\tPER 0 5\tAlice",
        "T2\tLOC 20 30\tParis",
        "T3\tPERSON 10 13\tBob",
        "T4\tLOC 17 22\tParys",
        "T5\tPER 9 13\t Bob",
    ]
    spans, problems = read_standoff(TEXT, lines, TAGS)
    assert spans == [Span(0, 5, "PER", "T1")]
    assert problems == [(2, "S01"), (3, "S02"), (4, "S03"), (5, "S04")]


def test_only_the_first_failing_check_is_reported():
    lines = [
        "T1\tMISC 30 40\tnowhere",
        "T2\tMISC 0 5\tAlicia",
    ]
    assert read_standoff(TEXT, lines, TAGS) == ([], [(1, "S01"), (2, "S02")])


def test_malformed_text_bound_lines_are_reported_and_reading_goes_on():
    lines = [
        "T1\tPER 0 five\tAlice",
        "T2 PER 10 13 Bob",
        "T3\tLOC 17 22\tParis",
    ]
    spans, problems = read_standoff(TEXT, lines, TAGS)
    assert spans == [Span(17, 22, "LOC", "T3")]
    assert problems == [(1, "S00"), (2, "S00")]


def test_other_lines_are_skipped_but_still_numbered():
    lines = [
        "T1\tPER 0 5\tAlice",
        "",
        "R1\tMeets Arg1:T1 Arg2:T2",
        "#1\tAnnotatorNotes T1\tcheck the spelling",
        "T2\tPER 10 13\tBob",
        "T3\tPER 10 14\tBob",
    ]
    spans, problems = read_standoff(TEXT, lines, TAGS)
    assert spans == [Span(0, 5, "PER", "T1"), Span(10, 13, "PER", "T2")]
    assert problems == [(6, "S03")]


def test_reader_is_reachable_through_the_brat_format_with_line_endings():
    standoff = "T1\tPER 0 5\tAlice\nR1\tMeets Arg1:T1 Arg2:T2\nT2\tPER 10 13\tBob\n"
    spans, problems = load("brat", TEXT, standoff.splitlines(keepends=True), TAGS)
    assert spans == [Span(0, 5, "PER", "T1"), Span(10, 13, "PER", "T2")]
    assert problems == []
