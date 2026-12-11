import pytest

from rubricate.scores import UnknownMetric, standings


def test_higher_scores_rank_first():
    rows = standings("bleu", {"base": 27.43, "big": 29.1, "tiny": 21.0})
    assert rows == [(1, "big", 29.1), (2, "base", 27.43), (3, "tiny", 21.0)]


def test_alias_resolves_to_lower_is_better_metric():
    rows = standings("Word-Error-Rate", {"a": 0.214, "b": 0.187, "c": 0.25})
    assert rows == [(1, "b", 0.187), (2, "a", 0.214), (3, "c", 0.25)]


def test_scores_equal_at_reported_precision_share_a_rank():
    rows = standings("BLEU", {"nmt-b": 27.43, "nmt-a": 27.38, "rbmt": 26.9})
    assert rows == [(1, "nmt-a", 27.38), (1, "nmt-b", 27.43), (3, "rbmt", 26.9)]


def test_error_rate_ties_keep_raw_values_and_alphabetical_order():
    rows = standings("cer", {"char-lstm": 0.0841, "char-cnn": 0.0838, "bpe": 0.0912})
    assert rows == [(1, "char-cnn", 0.0838), (1, "char-lstm", 0.0841), (3, "bpe", 0.0912)]


def test_top_keeps_every_system_tied_at_the_cutoff():
    results = {"crf": 0.8123, "bilstm": 0.8431, "bert": 0.9012, "rules": 0.8434}
    rows = standings("entity_f1", results, top=2)
    assert rows == [(1, "bert", 0.9012), (2, "bilstm", 0.8431), (2, "rules", 0.8434)]


def test_unknown_metric_raises_registry_error():
    with pytest.raises(UnknownMetric):
        standings("meteor", {"a": 0.3})


def test_top_below_one_is_rejected_and_empty_results_give_no_rows():
    with pytest.raises(ValueError):
        standings("bleu", {"a": 30.0}, top=0)
    assert standings("chrf", {}) == []
