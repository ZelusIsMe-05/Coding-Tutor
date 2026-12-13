from datetime import datetime, timedelta

from chronotag.transcript import Mention, TimedTranscript

STARTED = datetime(2024, 3, 5, 14, 30, 0)

MEETING_ROWS = [
    ("yesterday", "O", 0, 400),
    ("Maria", "B-PER", 450, 800),
    ("Lopez", "I-PER", 820, 1200),
    ("met", "O", 1250, 1500),
    ("Acme", "B-ORG", 1550, 1900),
    ("Corp", "I-ORG", 1950, 2300),
    ("'s", "I-ORG", 2300, 2450),
    ("board", "O", 2500, 2900),
]


def at(ms):
    return STARTED + timedelta(milliseconds=ms)


def test_mentions_are_placed_on_the_wall_clock():
    transcript = TimedTranscript.from_rows(STARTED, MEETING_ROWS)
    assert transcript.timed_mentions() == [
        Mention("PER", "Maria Lopez", at(450), at(1200)),
        Mention("ORG", "Acme Corp's", at(1550), at(2450)),
    ]


def test_kind_filter_keeps_one_entity_type():
    transcript = TimedTranscript.from_rows(STARTED, MEETING_ROWS)
    assert transcript.timed_mentions(kind="ORG") == [
        Mention("ORG", "Acme Corp's", at(1550), at(2450)),
    ]


def test_long_pause_splits_an_inside_run():
    rows = [("Paris", "B-LOC", 0, 500), ("Texas", "I-LOC", 2000, 2600)]
    short = TimedTranscript.from_rows(STARTED, rows, max_pause=timedelta(milliseconds=800))
    assert short.timed_mentions() == [
        Mention("LOC", "Paris", at(0), at(500)),
        Mention("LOC", "Texas", at(2000), at(2600)),
    ]
    patient = TimedTranscript.from_rows(STARTED, rows, max_pause=timedelta(seconds=2))
    assert patient.timed_mentions() == [Mention("LOC", "Paris Texas", at(0), at(2600))]


def test_pause_equal_to_the_limit_still_continues():
    rows = [("New", "B-LOC", 0, 300), ("York", "I-LOC", 1050, 1400)]
    transcript = TimedTranscript.from_rows(STARTED, rows, max_pause=timedelta(milliseconds=750))
    assert transcript.timed_mentions() == [Mention("LOC", "New York", at(0), at(1400))]


def test_inside_tag_of_another_type_opens_a_new_mention():
    rows = [("Apple", "B-ORG", 0, 300), ("Tim", "I-PER", 350, 600), ("Cook", "I-PER", 620, 900)]
    transcript = TimedTranscript.from_rows(STARTED, rows)
    assert transcript.timed_mentions() == [
        Mention("ORG", "Apple", at(0), at(300)),
        Mention("PER", "Tim Cook", at(350), at(900)),
    ]


def test_offsets_roll_over_midnight():
    late = datetime(2024, 12, 31, 23, 59, 59)
    transcript = TimedTranscript(late)
    transcript.add("happy", "O", 0, 600)
    transcript.add("Lisbon", "B-LOC", 1200, 1900)
    assert transcript.timed_mentions() == [
        Mention("LOC", "Lisbon", datetime(2025, 1, 1, 0, 0, 0, 200000), datetime(2025, 1, 1, 0, 0, 0, 900000)),
    ]


def test_empty_transcript_has_no_mentions():
    assert TimedTranscript(STARTED).timed_mentions() == []
