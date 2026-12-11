from datetime import timedelta

from notator.effort import annotator_effort


def entry(stamp, user="mkovacs", doc="news_0007", action="add_span"):
    return "\t".join((stamp, user, doc, action))


def test_short_gaps_are_summed_with_reading_credit():
    log = [
        entry("2024-03-05 09:00:00", action="open"),
        entry("2024-03-05 09:04:00"),
        entry("2024-03-05 09:15:00"),
    ]
    assert annotator_effort(log) == {"mkovacs": timedelta(minutes=16, seconds=30)}


def test_long_pause_starts_a_new_session():
    log = [
        entry("2024-03-05 09:00:00", action="open"),
        entry("2024-03-05 09:14:00"),
        entry("2024-03-05 09:20:00"),
    ]
    assert annotator_effort(log) == {"mkovacs": timedelta(minutes=9)}


def test_pause_equal_to_the_cutoff_still_counts():
    log = [entry("2024-03-05 10:00:00"), entry("2024-03-05 10:12:00")]
    assert annotator_effort(log) == {"mkovacs": timedelta(minutes=13, seconds=30)}


def test_account_spellings_are_merged_and_lines_sorted_by_time():
    log = [
        entry("2024-03-05 10:06:00", user="mkovacs"),
        entry("2024-03-05 10:00:00", user="M.Kovacs@lab.example.org", action="open"),
        entry("2024-03-05 10:02:30", user="m.kovacs"),
    ]
    assert annotator_effort(log) == {"mkovacs": timedelta(minutes=7, seconds=30)}


def test_gap_across_midnight_is_measured_as_elapsed_time():
    log = [entry("2024-03-05 23:58:00"), entry("2024-03-06 00:03:00")]
    assert annotator_effort(log) == {"mkovacs": timedelta(minutes=6, seconds=30)}


def test_comments_and_blank_lines_are_skipped_for_several_annotators():
    log = [
        "# export of project ner-news, 2024-03-05",
        "",
        entry("2024-03-05 09:00:00", user="ajohansson", doc="news_0001", action="open"),
        "   ",
        entry("2024-03-05 09:01:00", user="mkovacs", doc="news_0002", action="open"),
        entry("2024-03-05 09:05:00", user="ajohansson", doc="news_0001"),
        entry("2024-03-05 09:40:00", user="ajohansson", doc="news_0001"),
        entry("2024-03-05 09:45:00", user="mkovacs", doc="news_0002"),
    ]
    assert annotator_effort(log) == {
        "ajohansson": timedelta(minutes=8),
        "mkovacs": timedelta(minutes=3),
    }


def test_log_without_actions_gives_empty_report():
    assert annotator_effort([]) == {}
    assert annotator_effort(["# nothing exported yet", "", "\n"]) == {}
