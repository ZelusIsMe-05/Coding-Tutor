from collections import Counter

import pytest

from gauger.benchmark import judge_similarity
from gauger.space import WordSpace


def make_space():
    return WordSpace({
        "cat": {"pet": 3.0, "fur": 2.0, "meow": 1.0},
        "dog": {"pet": 3.0, "fur": 1.0, "bark": 2.0},
        "puppy": {"pet": 2.0, "bark": 1.0, "young": 2.0},
        "car": {"road": 3.0, "engine": 2.0},
        "truck": {"road": 2.0, "engine": 2.0, "cargo": 1.0},
    })


def test_rank_correlation_of_ratings_and_cosines():
    pairs = [
        ("car", "truck", 9.0),
        ("cat", "dog", 8.0),
        ("dog", "puppy", 6.5),
        ("cat", "puppy", 7.0),
        ("cat", "car", 1.0),
    ]
    rho, coverage = judge_similarity(make_space(), pairs)
    assert rho == pytest.approx(0.9)
    assert coverage == 1.0


def test_tied_values_share_their_average_rank():
    pairs = [
        ("car", "truck", 8.0),
        ("cat", "dog", 8.0),
        ("dog", "puppy", 5.0),
        ("cat", "car", 1.0),
        ("dog", "truck", 2.0),
    ]
    rho, _ = judge_similarity(make_space(), pairs)
    assert rho == pytest.approx(18 / 19)


def test_pairs_with_unknown_words_are_skipped():
    pairs = [
        ("cat", "dog", 8.0),
        ("car", "truck", 9.0),
        ("cat", "unicorn", 3.0),
        ("dragon", "dog", 2.0),
        ("dog", "puppy", 6.0),
    ]
    rho, coverage = judge_similarity(make_space(), pairs)
    assert rho == pytest.approx(1.0)
    assert coverage == pytest.approx(0.6)


def test_benchmark_leaves_lookup_statistics_untouched():
    space = make_space()
    space.cosine("cat", "dog")
    judge_similarity(space, [("cat", "dog", 8.0), ("car", "truck", 9.0), ("cat", "unicorn", 1.0)])
    assert space.usage == Counter({"cat": 1, "dog": 1})
    assert space.misses == Counter()
    assert space.recording is True
    space.cosine("car", "truck")
    assert space.usage["car"] == 1


def test_a_paused_space_stays_paused():
    space = make_space()
    space.recording = False
    judge_similarity(space, [("cat", "dog", 8.0), ("car", "truck", 9.0)])
    assert space.recording is False
    assert space.usage == Counter()


def test_low_coverage_raises_and_restores_recording():
    space = make_space()
    pairs = [("cat", "dog", 8.0), ("cat", "unicorn", 3.0), ("yeti", "dog", 2.0)]
    with pytest.raises(ValueError):
        judge_similarity(space, pairs)
    assert space.recording is True
    assert space.misses == Counter()
    rho, coverage = judge_similarity(space, pairs, min_coverage=0.3)
    assert rho == 0.0
    assert coverage == pytest.approx(1 / 3)


def test_constant_similarities_give_zero_and_empty_benchmark_is_rejected():
    space = make_space()
    rho, coverage = judge_similarity(space, [("cat", "car", 2.0), ("dog", "truck", 1.0), ("puppy", "car", 3.0)])
    assert (rho, coverage) == (0.0, 1.0)
    with pytest.raises(ValueError):
        judge_similarity(space, [])
