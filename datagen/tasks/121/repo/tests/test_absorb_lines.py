import pytest

from vicinal.ingest import absorb_lines
from vicinal.space import CooccurrenceTable


def test_neighbours_get_linearly_decayed_weights():
    table = CooccurrenceTable()
    absorb_lines(table, ["red green blue"], window=3)
    assert table.weight("red", "green") == pytest.approx(1.0)
    assert table.weight("green", "blue") == pytest.approx(1.0)
    assert table.weight("red", "blue") == pytest.approx(2 / 3)
    assert table.weight("blue", "red") == pytest.approx(2 / 3)


def test_each_pair_is_recorded_once_in_both_directions():
    table = CooccurrenceTable()
    kept = absorb_lines(table, ["cold rain"], window=1)
    assert kept == 2
    assert table.weight("cold", "rain") == pytest.approx(1.0)
    assert table.weight("rain", "cold") == pytest.approx(1.0)
    assert table.vocabulary() == ["cold", "rain"]


def test_numbers_possessives_and_elongations_follow_the_scrubber():
    table = CooccurrenceTable()
    kept = absorb_lines(table, ["Anna's 42 cats", "Sooo goooood!"], window=2)
    assert kept == 5
    assert table.weight("anna", "<num>") == pytest.approx(1.0)
    assert table.weight("cats", "anna") == pytest.approx(0.5)
    assert table.weight("soo", "good") == pytest.approx(1.0)
    assert table.vocabulary() == ["<num>", "anna", "cats", "good", "soo"]


def test_hyphenated_compounds_stay_single_tokens():
    table = CooccurrenceTable()
    absorb_lines(table, ["A well-known fact."], window=1)
    assert table.vocabulary() == ["fact", "well-known"]
    assert table.weight("well-known", "fact") == pytest.approx(1.0)


def test_discarded_stop_tokens_do_not_hold_a_window_position():
    table = CooccurrenceTable()
    kept = absorb_lines(table, ["cup of tea"], window=1)
    assert kept == 2
    assert table.weight("cup", "tea") == pytest.approx(1.0)


def test_windows_stop_at_line_boundaries():
    table = CooccurrenceTable()
    lines = (line for line in ["alpha beta", "   ", "gamma delta"])
    kept = absorb_lines(table, lines, window=2)
    assert kept == 4
    assert table.weight("alpha", "beta") == pytest.approx(1.0)
    assert table.weight("beta", "gamma") == 0.0
    assert table.weight("gamma", "delta") == pytest.approx(1.0)


def test_window_below_one_is_rejected():
    table = CooccurrenceTable()
    with pytest.raises(ValueError):
        absorb_lines(table, ["red green"], window=0)
    assert table.vocabulary() == []
