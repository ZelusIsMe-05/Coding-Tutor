from math import log2

import pytest

from colloca.space import PPMISpace


def write_counts(tmp_path, lines):
    path = tmp_path / "pairs.tsv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_weights_are_positive_pmi_in_bits(tmp_path):
    path = write_counts(tmp_path, [
        "# word\tcontext\tcount",
        "coffee\tbean\t3",
        "coffee\tcup\t2",
        "",
        "coffee\tcup\t3",
        "tea\tcup\t3",
        "tea\tleaf\t3",
        "tea\tbean\t2",
        "coffee\tleaf\t1",
    ])
    space = PPMISpace.from_count_file(path)
    assert space.words() == ["coffee", "tea"]
    assert space.row("coffee") == pytest.approx({"bean": log2(42 / 24), "cup": log2(70 / 64)})
    assert space.row("tea") == pytest.approx({"leaf": log2(42 / 18)})


def test_pair_exactly_at_the_minimum_count_is_kept(tmp_path):
    path = write_counts(tmp_path, [
        "red\tapple\t3",
        "red\tcar\t3",
        "green\tleaf\t3",
        "green\tapple\t2",
    ])
    space = PPMISpace.from_count_file(path)
    assert space.row("red") == pytest.approx({"apple": log2(1.5), "car": log2(1.5)})
    assert space.row("green") == pytest.approx({"leaf": log2(3)})
    assert space.weight("green", "apple") == 0.0


def test_words_without_a_positive_cell_are_left_out(tmp_path):
    path = write_counts(tmp_path, ["the\tx\t4", "the\ty\t4", "a\tx\t4", "b\ty\t4"])
    space = PPMISpace.from_count_file(path)
    assert "the" not in space
    assert space.row("a") == pytest.approx({"x": 1.0})
    assert space.row("b") == pytest.approx({"y": 1.0})


def test_rare_pairs_only_give_an_empty_space(tmp_path):
    path = write_counts(tmp_path, ["café\tcup\t2", "tea\tcup\t1", "tea\tpot\t2"])
    space = PPMISpace.from_count_file(path)
    assert len(space) == 0


def test_malformed_lines_are_rejected_with_their_number(tmp_path):
    path = write_counts(tmp_path, ["coffee\tcup\t4", "# comment", "tea\tcup"])
    with pytest.raises(ValueError, match="line 3"):
        PPMISpace.from_count_file(path)
    path = write_counts(tmp_path, ["coffee\tcup\tmany"])
    with pytest.raises(ValueError, match="line 1"):
        PPMISpace.from_count_file(path)
