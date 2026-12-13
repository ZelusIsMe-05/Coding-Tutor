from datetime import datetime

import pytest

from almanac.normalize import resolve_dates

# A Tuesday; its ISO week is 2024-W10.
ANCHOR = datetime(2024, 3, 5, 9, 30)


def test_single_word_dates_are_resolved_to_days():
    tokens = ["I", "called", "Yesterday", "and", "will", "call", "tomorrow", "."]
    tags = ["O", "O", "U-DATE", "O", "O", "O", "U-DATE", "O"]
    assert resolve_dates(tokens, tags, ANCHOR) == [(2, 3, "2024-03-04"), (6, 7, "2024-03-06")]


def test_week_expressions_get_week_values():
    tokens = ["See", "you", "next", "week", "or", "in", "2", "weeks", ",", "not", "like", "last", "week"]
    tags = ["O", "O", "B-DATE", "L-DATE", "O", "B-DATE", "I-DATE", "L-DATE", "O", "O", "O", "B-DATE", "L-DATE"]
    assert resolve_dates(tokens, tags, ANCHOR) == [
        (2, 4, "2024-W11"),
        (5, 8, "2024-W12"),
        (11, 13, "2024-W09"),
    ]


def test_hour_offsets_are_added_to_the_full_anchor_time():
    anchor = datetime(2024, 3, 5, 20, 0)
    tokens = ["Filed", "3", "days", "ago", ",", "due", "in", "40", "hours"]
    tags = ["O", "B-DATE", "I-DATE", "L-DATE", "O", "O", "B-DATE", "I-DATE", "L-DATE"]
    assert resolve_dates(tokens, tags, anchor) == [(1, 4, "2024-03-02"), (6, 9, "2024-03-07")]


def test_week_values_use_the_iso_year_around_new_year():
    anchor = datetime(2024, 12, 30, 23, 15)
    tokens = ["Ship", "it", "This", "week", "or", "next", "week", ",", "not", "in", "2", "hours"]
    tags = ["O", "O", "B-DATE", "L-DATE", "O", "B-DATE", "L-DATE", "O", "O", "B-DATE", "I-DATE", "L-DATE"]
    assert resolve_dates(tokens, tags, anchor) == [
        (2, 4, "2025-W01"),
        (5, 7, "2025-W02"),
        (9, 12, "2024-12-31"),
    ]


def test_other_labels_are_ignored_and_unknown_forms_give_none():
    tokens = ["Paris", "last", "summer", "was", "great", "Today"]
    tags = ["U-LOC", "B-DATE", "L-DATE", "O", "O", "U-DATE"]
    assert resolve_dates(tokens, tags, ANCHOR) == [(1, 3, None), (5, 6, "2024-03-05")]


def test_span_opened_by_a_stray_inside_tag_is_still_resolved():
    tokens = ["back", "in", "5", "days"]
    tags = ["O", "I-DATE", "I-DATE", "L-DATE"]
    assert resolve_dates(tokens, tags, ANCHOR) == [(1, 4, "2024-03-10")]


def test_mismatched_tokens_and_tags_raise_value_error():
    with pytest.raises(ValueError):
        resolve_dates(["today", "and"], ["U-DATE"], ANCHOR)
