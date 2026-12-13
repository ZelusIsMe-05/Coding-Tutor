import pytest

from windrow.cooc import CooccurrenceTable


def test_pairs_are_weighted_by_inverse_distance():
    table = CooccurrenceTable()
    assert table.scan(["a", "b", "c"]) == 3
    assert table.weight("a", "b") == 1.0
    assert table.weight("b", "c") == 1.0
    assert table.weight("c", "a") == 0.5


def test_window_limits_how_far_back_pairs_reach():
    table = CooccurrenceTable()
    assert table.scan(["a", "b", "c", "d"], window=1) == 3
    assert table.weight("c", "d") == 1.0
    assert table.weight("a", "c") == 0.0


def test_repeated_scans_accumulate_symmetric_weights():
    table = CooccurrenceTable()
    table.scan(["x", "y"])
    table.scan(["y", "x"])
    assert table.weight("x", "y") == 2.0
    assert table.partners("x") == [("y", 2.0)]


def test_identical_words_are_not_paired_but_keep_their_slot():
    table = CooccurrenceTable()
    assert table.scan(["la", "la", "land"]) == 2
    assert table.weight("la", "land") == 1.5
    assert table.weight("la", "la") == 0.0


def test_generator_stream_is_read_once():
    table = CooccurrenceTable()
    stream = (word for word in "a b a c".split())
    assert table.scan(stream, window=3) == 5
    assert table.weight("a", "b") == 2.0
    assert table.weight("a", "c") == pytest.approx(1.0 + 1.0 / 3.0)
    assert table.weight("b", "c") == 0.5


def test_window_below_one_raises_the_table_window_error():
    table = CooccurrenceTable()
    with pytest.raises(CooccurrenceTable.WindowError):
        table.scan(["a", "b"], window=0)
    with pytest.raises(CooccurrenceTable.WindowError):
        table.scan([], window=-2)
    assert table.partners("a") == []
