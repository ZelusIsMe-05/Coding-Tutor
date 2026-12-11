import pytest

from markovia.counts import NgramCounts
from markovia.errors import MarkoviaError, UnknownSmoother, ZeroProbability
from markovia.evaluate import EmptyHeldout, heldout_perplexity

TRAIN = [["the", "cat", "sat"], ["the", "dog", "sat"], ["a", "cat", "ran"]]
HELDOUT = [["the", "cat", "ran"]]


def bigrams():
    return NgramCounts.from_sentences(TRAIN, order=2)


def test_laplace_is_the_default_smoothing():
    # predictable vocabulary: the cat sat dog a ran <eos>  (V = 7)
    # P(the|<bos>)=3/10, P(cat|the)=2/9, P(ran|cat)=2/9, P(<eos>|ran)=2/8
    assert heldout_perplexity(bigrams(), HELDOUT) == pytest.approx(270 ** 0.25)


def test_registered_aliases_and_spellings_are_accepted():
    counts = bigrams()
    assert heldout_perplexity(counts, HELDOUT, "Add_One") == pytest.approx(270 ** 0.25)
    # unsmoothed: 2/3 * 1/2 * 1/2 * 1/1 = 1/6
    assert heldout_perplexity(counts, HELDOUT, "unsmoothed") == pytest.approx(6 ** 0.25)


def test_lidstone_uses_the_registered_estimator():
    # (2.5/6.5) * (1.5/5.5) * (1.5/5.5) * (1.5/4.5) = 15/1573
    assert heldout_perplexity(bigrams(), HELDOUT, "lidstone") == pytest.approx((1573 / 15) ** 0.25)


def test_order_of_the_counts_drives_padding_and_contexts():
    trigrams = NgramCounts.from_sentences(TRAIN, order=3)
    # P(the|<bos> <bos>)=3/10, P(cat|<bos> the)=2/9, P(ran|the cat)=1/8, P(<eos>|cat ran)=2/8
    assert heldout_perplexity(trigrams, HELDOUT) == pytest.approx(480 ** 0.25)


def test_perplexity_is_pooled_over_all_predicted_tokens():
    sentences = [["the", "cat", "ran"], ["a", "dog"]]
    # second sentence: P(a|<bos>)=2/10, P(dog|a)=1/8, P(<eos>|dog)=1/8; 7 predictions in total
    assert heldout_perplexity(bigrams(), sentences) == pytest.approx(86400 ** (1 / 7))


def test_zero_probability_reports_the_ngram():
    with pytest.raises(ZeroProbability) as info:
        heldout_perplexity(bigrams(), [["the", "cat", "barked"]], "mle")
    assert info.value.ngram == ("cat", "barked")


def test_unknown_smoothing_name_raises_registry_error():
    with pytest.raises(UnknownSmoother) as info:
        heldout_perplexity(bigrams(), HELDOUT, "kneser-ney")
    assert info.value.name == "kneser-ney"


def test_empty_heldout_set_is_rejected():
    with pytest.raises(EmptyHeldout) as info:
        heldout_perplexity(bigrams(), [])
    assert isinstance(info.value, MarkoviaError)
