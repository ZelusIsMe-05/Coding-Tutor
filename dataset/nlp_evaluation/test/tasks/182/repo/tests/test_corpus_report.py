import pytest

from plumbline.measures import MetricId
from plumbline.registry import UnknownMetricError
from plumbline.report import corpus_report

HYPOTHESES = ["The cat sat on the mat.", "hello world"]
REFERENCES = ["the cat sat on a mat", "Hello, big world!"]


def test_scores_are_micro_averaged_over_the_corpus():
    report = corpus_report(HYPOTHESES, REFERENCES, ["wer"])
    assert list(report) == [MetricId.WER]
    # 1 + 1 word errors over 6 + 3 reference words (the sentence mean would be 0.25)
    assert report[MetricId.WER] == pytest.approx(2 / 9)


def test_aliases_names_and_ids_resolve_to_metric_keys():
    report = corpus_report(HYPOTHESES, REFERENCES, ["Word-Error-Rate", MetricId.CER, "f1"])
    assert list(report) == [MetricId.WER, MetricId.CER, MetricId.TOKEN_F1]
    assert report[MetricId.WER] == pytest.approx(2 / 9)
    assert report[MetricId.CER] == pytest.approx(7 / 35)
    assert report[MetricId.TOKEN_F1] == pytest.approx(14 / 17)


def test_metric_requested_twice_is_scored_once_in_first_request_order():
    report = corpus_report(HYPOTHESES, REFERENCES, ["F1", "wer", "token_f1", "word error rate"])
    assert list(report) == [MetricId.TOKEN_F1, MetricId.WER]
    assert report[MetricId.TOKEN_F1] == pytest.approx(14 / 17)


def test_case_and_punctuation_do_not_count_as_errors():
    report = corpus_report(["Hello, World!"], ["hello world"], ["WER", "CER", "bag-f1"])
    assert report == {MetricId.WER: 0.0, MetricId.CER: 0.0, MetricId.TOKEN_F1: 1.0}


def test_unknown_metric_name_raises_the_registry_error():
    with pytest.raises(UnknownMetricError):
        corpus_report(HYPOTHESES, REFERENCES, ["meteor"])


def test_misaligned_or_empty_corpora_are_rejected():
    with pytest.raises(ValueError):
        corpus_report(HYPOTHESES, REFERENCES[:1], ["wer"])
    with pytest.raises(ValueError):
        corpus_report([], [], ["wer"])
