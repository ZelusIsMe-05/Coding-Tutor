import pytest

from augury.estimators import UnknownEstimator
from augury.model import NgramModel

CORPUS = ["The cat sat.", "The cat ran 3 miles!", "A dog sat."]


def bigram_model(min_count=1):
    return NgramModel(order=2, min_count=min_count).fit(CORPUS)


def test_single_factor_is_normalized_like_training_text():
    model = bigram_model()
    assert model.probe("P(Sat | CAT)") == pytest.approx(0.5)


def test_factors_multiply_and_accept_sentence_markers():
    model = bigram_model()
    assert model.probe("P(the | <s>) * p(cat|the) * P( sat | cat )") == pytest.approx(1 / 3)


def test_numbers_share_one_token():
    model = bigram_model()
    assert model.probe("P(miles | 42)") == pytest.approx(1.0)
    assert model.probe("P(1,000)") == pytest.approx(1 / 14)


def test_words_outside_the_vocabulary_become_unknown():
    model = bigram_model(min_count=2)
    assert model.probe("P(zebra | Dog)") == pytest.approx(0.6)
    assert model.probe("P(zebra | Dog)", estimator="laplace") == pytest.approx(0.4)


def test_estimator_aliases_resolve_through_the_registry():
    model = bigram_model()
    assert model.probe("P(dog | a)", estimator="Add-One") == pytest.approx(2 / 11)
    assert model.probe("P(dog | a)", estimator="jeffreys perks") == pytest.approx(0.25)


def test_unseen_context_has_no_counts():
    model = bigram_model()
    assert model.probe("P(cat | dog sat)") == 0.0
    assert model.probe("P(cat | dog sat)", estimator="laplace") == pytest.approx(0.1)


def test_unknown_estimator_raises_the_registry_error():
    model = bigram_model()
    with pytest.raises(UnknownEstimator):
        model.probe("P(cat | the)", estimator="kneser-ney")


def test_malformed_factors_are_rejected():
    model = bigram_model()
    for bad in ["P(cat | the", "cat | the", "P(cat the)", "P(the) P(cat | the)", ""]:
        with pytest.raises(ValueError):
            model.probe(bad)
