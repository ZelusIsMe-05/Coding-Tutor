import math

import pytest

from simvane.probing import stream_neighbours

ROWS = {
    "cat": {"purr": 2.0, "pet": 1.0},
    "kitten": {"purr": 1.0, "pet": 1.0},
    "dog": {"bark": 2.0, "pet": 1.0},
    "hamster": {"pet": 1.0},
    "gerbil": {"pet": 1.0},
    "car": {"drive": 3.0, "road": 1.0},
    "the": {},
}


def test_valid_probe_gets_its_closest_words():
    [(probe, code, neighbours)] = list(stream_neighbours(ROWS, ["cat"]))
    assert (probe, code) == ("cat", None)
    assert [word for word, _ in neighbours] == ["kitten", "gerbil", "hamster"]
    assert [score for _, score in neighbours] == pytest.approx(
        [3 / math.sqrt(10), 1 / math.sqrt(5), 1 / math.sqrt(5)]
    )


def test_ties_are_broken_alphabetically_and_k_limits_the_list():
    [(_, _, neighbours)] = list(stream_neighbours(ROWS, ["gerbil"], k=4))
    assert [word for word, _ in neighbours] == ["hamster", "kitten", "cat", "dog"]
    assert [score for _, score in neighbours] == pytest.approx(
        [1.0, 1 / math.sqrt(2), 1 / math.sqrt(5), 1 / math.sqrt(5)]
    )


def test_rejected_probes_carry_the_validation_codes():
    probes = ["", "hot dog", "Cat", "zebra", "cat", "cat", "  "]
    results = list(stream_neighbours(ROWS, probes, k=1))
    assert [(probe, code) for probe, code, _ in results] == [
        ("", "V001"),
        ("hot dog", "V002"),
        ("Cat", "V003"),
        ("zebra", "V003"),
        ("cat", None),
        ("cat", "V004"),
        ("  ", "V001"),
    ]
    assert [neighbours for _, code, neighbours in results if code is not None] == [[]] * 6


def test_words_without_shared_contexts_are_never_listed():
    results = list(stream_neighbours(ROWS, ["the", "car"]))
    assert results == [("the", None, []), ("car", None, [])]


def test_probes_are_read_one_at_a_time():
    def probes():
        yield "dog"
        yield "zebra"
        raise AssertionError("the probe stream was read ahead of the consumer")

    stream = stream_neighbours(ROWS, probes(), k=2)
    probe, code, neighbours = next(stream)
    assert (probe, code) == ("dog", None)
    assert [word for word, _ in neighbours] == ["gerbil", "hamster"]
    assert next(stream) == ("zebra", "V003", [])


def test_k_below_one_is_rejected_when_the_stream_starts():
    stream = stream_neighbours(ROWS, ["cat"], k=0)
    with pytest.raises(ValueError):
        next(stream)
