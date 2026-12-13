import math

import pytest

from scoreline.bleu import BleuLedger


def test_segment_statistics_follow_the_ledger_layout():
    ledger = BleuLedger(max_order=2)
    ledger.accumulate("sysA", "the cat sat on the mat", ["the cat is on the mat"])
    ledger.accumulate("sysB", "mat", ["the mat"])
    assert ledger.stats("sysA") == {"hyp_len": 6, "ref_len": 6, "matches": [5, 3], "totals": [6, 5]}
    assert ledger.stats("sysB") == {"hyp_len": 1, "ref_len": 2, "matches": [1, 0], "totals": [1, 0]}


def test_punctuation_and_numbers_are_tokenized_like_the_scorer():
    ledger = BleuLedger(max_order=1)
    ledger.accumulate("sysA", "It costs 3.5 euros.", ["it costs 3.5 euros ."])
    assert ledger.stats("sysA") == {"hyp_len": 5, "ref_len": 5, "matches": [4], "totals": [5]}


def test_case_folding_follows_the_ledger_setting():
    folded = BleuLedger(max_order=2, lowercase=True)
    folded.accumulate("sysA", "The Cat", ["the cat"])
    exact = BleuLedger(max_order=2)
    exact.accumulate("sysA", "The Cat", ["the cat"])
    assert folded.stats("sysA")["matches"] == [2, 1]
    assert exact.stats("sysA")["matches"] == [0, 0]


def test_effective_reference_length_is_closest_and_shorter_on_ties():
    ledger = BleuLedger(max_order=1)
    ledger.accumulate("sysA", "a b c d", ["a b c d e", "a b c", "a b c d e f g"])
    ledger.accumulate("sysA", "a b c d e f", ["a", "a b c d e f g"])
    assert ledger.stats("sysA")["ref_len"] == 10
    assert ledger.stats("sysA")["hyp_len"] == 10


def test_matches_are_clipped_to_the_best_single_reference():
    ledger = BleuLedger(max_order=1)
    ledger.accumulate("sysA", "the the the", ["the cat", "the the dog"])
    assert ledger.stats("sysA") == {"hyp_len": 3, "ref_len": 3, "matches": [2], "totals": [3]}


def test_statistics_add_up_per_system_and_drive_corpus_bleu():
    ledger = BleuLedger(max_order=1)
    ledger.accumulate("sysA", "a b c", ["a b c d e"])
    ledger.accumulate("sysA", "x y", ["x y"])
    ledger.accumulate("sysB", "a b c d e", ["a b c d e"])
    assert ledger.stats("sysA") == {"hyp_len": 5, "ref_len": 7, "matches": [5], "totals": [5]}
    assert ledger.corpus_bleu("sysA") == pytest.approx(100 * math.exp(1 - 7 / 5))
    assert ledger.corpus_bleu("sysB") == pytest.approx(100.0)
    assert ledger.systems() == ["sysA", "sysB"]


def test_segment_without_references_is_rejected_before_recording():
    ledger = BleuLedger()
    with pytest.raises(ValueError):
        ledger.accumulate("sysC", "anything at all", [])
    assert "sysC" not in ledger.systems()
