import pytest

from jurybox.board import Leaderboard, UnknownMetricError

REFERENCES = ["the cat sat", "a dog barked", "it rained today"]

SYSTEMS = {
    "baseline": ["the cat sat", "dog barked loudly", "it rained"],
    "tuned": ["the cat sat", "a dog barked", "it is raining today"],
    "ensemble": ["cat sat", "a dog barked", "it rained today"],
}

# Corpus scores of the three systems:
#   exact     baseline 1/3    ensemble 2/3    tuned 2/3
#   wer       baseline 3/9    ensemble 1/9    tuned 2/9   (lower is better)
#   token_f1  baseline 0.822  ensemble 0.933  tuned 0.857


def make_board():
    board = Leaderboard(REFERENCES)
    for name, outputs in SYSTEMS.items():
        board.add_system(name, outputs)
    return board


def hypothesis_words(hypotheses, references):
    return float(sum(len(h.split()) for h in hypotheses))


def test_aliases_resolve_and_error_rates_count_lower_as_better():
    result = make_board().metric_agreement(["EM", "Word-Error-Rate"])
    assert result == pytest.approx({("exact", "wer"): 2 / 3})


def test_every_pair_of_distinct_metrics_is_reported():
    result = make_board().metric_agreement(["wer", "token_f1", "exact"])
    assert result == pytest.approx({
        ("exact", "token_f1"): 2 / 3,  # ensemble and tuned tie on exact match
        ("exact", "wer"): 2 / 3,
        ("token_f1", "wer"): 1.0,
    })


def test_registered_metrics_keep_their_direction_and_canonical_name():
    board = make_board()
    assert board.register("Verbosity", hypothesis_words, higher_is_better=False, aliases=["len"]) == "verbosity"
    # fewer words is better: baseline 8, ensemble 8, tuned 10, so no system pair is ordered alike
    assert board.metric_agreement(["LEN", "exact"]) == pytest.approx({("exact", "verbosity"): 0.0})


def test_names_of_one_metric_count_once():
    board = make_board()
    assert board.metric_agreement(["wer", "WER", "em"]) == pytest.approx({("exact", "wer"): 2 / 3})
    with pytest.raises(ValueError):
        board.metric_agreement(["WER", "word error rate"])


def test_unknown_metric_raises_the_registry_error():
    with pytest.raises(UnknownMetricError):
        make_board().metric_agreement(["exact", "bleurt"])


def test_a_single_system_cannot_be_compared():
    board = Leaderboard(REFERENCES)
    board.add_system("solo", SYSTEMS["tuned"])
    with pytest.raises(ValueError):
        board.metric_agreement(["exact", "wer"])
