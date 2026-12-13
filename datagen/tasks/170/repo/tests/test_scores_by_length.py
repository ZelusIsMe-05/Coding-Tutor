import pytest

from assize.metrics import UnknownMetric
from assize.runs import SystemRun

SEGMENTS = [
    # (hypothesis, reference)                                    ref tokens, word edits
    ("the cat sat", "the cat sat"),                                # 3, 0
    ("a frog", "a dog"),                                           # 2, 1
    ("she read old books", "she reads old books daily"),           # 5, 2
    ("we will meet at noon today", "we will meet at noon today"),  # 6, 0
    ("the quick brown fox jumped over a lazy dog",
     "the quick brown fox jumps over the lazy dog"),               # 9, 2
]


def make_run(edges=(3, 6)):
    run = SystemRun("baseline", edges=edges)
    run.extend(SEGMENTS)
    return run


def test_each_bucket_is_scored_as_a_pooled_corpus():
    # buckets 1-3, 4-6, 7+: WER 1/5, 2/11 and 2/9 (a mean of sentence WERs would give 0.25 first)
    assert make_run().scores_by_length("wer") == pytest.approx([1 / 5, 2 / 11, 2 / 9])


def test_metric_names_go_through_the_registry():
    run = make_run()
    expected = pytest.approx([1 / 5, 2 / 11, 2 / 9])
    assert run.scores_by_length("WER") == expected
    assert run.scores_by_length("Word_Error_Rate") == expected


def test_unregistered_metric_raises_the_registry_error():
    with pytest.raises(UnknownMetric):
        make_run().scores_by_length("rouge-zz")


def test_length_equal_to_an_edge_stays_in_that_bucket():
    run = SystemRun("tiny", edges=(2,))
    run.add("a b", "a b")
    run.add("x y z", "c d e")
    assert run.scores_by_length("em") == [100.0, 0.0]


def test_small_buckets_get_none():
    scores = make_run().scores_by_length("wer", min_segments=2)
    assert len(scores) == 3
    assert scores[:2] == pytest.approx([1 / 5, 2 / 11])
    assert scores[2] is None


def test_empty_bucket_gets_none():
    scores = make_run(edges=(3, 6, 12)).scores_by_length("wer")
    assert len(scores) == 4
    assert scores[:3] == pytest.approx([1 / 5, 2 / 11, 2 / 9])
    assert scores[3] is None


def test_min_segments_below_one_is_rejected():
    with pytest.raises(ValueError):
        make_run().scores_by_length("wer", min_segments=0)
