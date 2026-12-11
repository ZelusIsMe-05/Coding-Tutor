import pytest

from scorebook.errors import SegmentMismatch
from scorebook.metrics import get_metric
from scorebook.significance import paired_bootstrap

REFS = ["a b c", "d e f g", "h i"]
GOOD = ["a b c", "d e f x", "h i"]   # word edits 0, 1, 0
BAD = ["a x c", "d x x g", "h x"]    # word edits 1, 2, 1


def test_full_set_scores_are_corpus_level():
    refs = ["yes", "the cat sat on the mat"]
    system_a = ["no", "the cat sat on the mat"]
    system_b = ["yes", "a cat sat on a mat"]
    outcome = paired_bootstrap(get_metric("wer"), refs, system_a, system_b, samples=50)
    assert outcome.score_a == pytest.approx(1 / 7)
    assert outcome.score_b == pytest.approx(2 / 7)
    assert outcome.samples == 50


def test_lower_error_rate_wins_every_resample():
    outcome = paired_bootstrap(get_metric("wer"), REFS, GOOD, BAD, samples=200, seed=3)
    assert outcome.wins_a == 200
    assert outcome.p_value == 0.0
    assert (outcome.score_a, outcome.score_b) == (pytest.approx(1 / 9), pytest.approx(4 / 9))


def test_higher_is_better_for_overlap_metrics():
    f_measure = get_metric("unigram_f")
    better = paired_bootstrap(f_measure, REFS, GOOD, BAD, samples=100)
    worse = paired_bootstrap(f_measure, REFS, BAD, GOOD, samples=100)
    assert better.wins_a == 100
    assert worse.wins_a == 0
    assert worse.p_value == 1.0
    assert better.score_a == pytest.approx(16 / 18)
    assert better.score_b == pytest.approx(10 / 18)


def test_ties_are_not_wins():
    outcome = paired_bootstrap(get_metric("wer"), REFS, BAD, list(BAD), samples=100)
    assert outcome.wins_a == 0
    assert outcome.p_value == 1.0
    assert outcome.score_a == outcome.score_b == pytest.approx(4 / 9)


def test_same_seed_gives_the_same_outcome():
    refs = ["a b c d", "e f g h", "i j k l", "m n o p"]
    system_a = ["a b c d", "e x g h", "i j k l", "x x x p"]   # edits 0, 1, 0, 3
    system_b = ["a x c d", "e f g h", "i x x l", "m n o p"]   # edits 1, 0, 2, 0
    wer = get_metric("wer")
    first = paired_bootstrap(wer, refs, system_a, system_b, samples=300, seed=11)
    again = paired_bootstrap(wer, refs, system_a, system_b, samples=300, seed=11)
    assert first == again
    assert 0 < first.wins_a < 300
    assert (first.score_a, first.score_b) == (pytest.approx(4 / 16), pytest.approx(3 / 16))


def test_invalid_arguments_are_rejected():
    wer = get_metric("wer")
    with pytest.raises(ValueError):
        paired_bootstrap(wer, REFS, GOOD, BAD, samples=0)
    with pytest.raises(SegmentMismatch):
        paired_bootstrap(wer, REFS, GOOD, BAD[:2])
