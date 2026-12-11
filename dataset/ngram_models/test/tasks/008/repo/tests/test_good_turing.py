import pytest

from grammeter.counts import NgramCounter
from grammeter.errors import NgramError


def bigram_counter():
    counter = NgramCounter(order=2)
    counter.update_many([
        ["the", "cat", "sat"],
        ["the", "cat", "ran"],
        ["the", "dog", "sat"],
    ])
    return counter


def test_rare_counts_are_discounted_with_good_turing():
    adjusted, _ = bigram_counter().good_turing(2)
    assert adjusted == pytest.approx({
        ("<s>", "the"): 3.0,
        ("the", "cat"): 1.5,
        ("sat", "</s>"): 1.5,
        ("cat", "sat"): 0.8,
        ("cat", "ran"): 0.8,
        ("ran", "</s>"): 0.8,
        ("the", "dog"): 0.8,
        ("dog", "sat"): 0.8,
    })


def test_unseen_mass_is_the_share_of_singletons():
    _, unseen = bigram_counter().good_turing(2)
    assert unseen == pytest.approx(5 / 12)


def test_counts_reaching_k_keep_their_raw_value():
    adjusted, unseen = bigram_counter().good_turing(2, k=2)
    assert adjusted[("cat", "sat")] == pytest.approx(0.8)
    assert adjusted[("the", "cat")] == 2.0
    assert adjusted[("<s>", "the")] == 3.0
    assert unseen == pytest.approx(5 / 12)


def test_k_of_one_leaves_every_count_unchanged():
    adjusted, _ = bigram_counter().good_turing(2, k=1)
    assert adjusted[("cat", "ran")] == 1.0
    assert adjusted[("sat", "</s>")] == 2.0
    assert sorted(set(adjusted.values())) == [1.0, 2.0, 3.0]


def test_each_order_is_smoothed_from_its_own_table():
    adjusted, unseen = bigram_counter().good_turing(1)
    assert set(adjusted) == {("the",), ("cat",), ("sat",), ("ran",), ("dog",), ("</s>",)}
    assert adjusted[("ran",)] == pytest.approx(2.0)
    assert unseen == pytest.approx(2 / 12)


def test_order_outside_the_model_is_rejected_with_its_code():
    counter = bigram_counter()
    with pytest.raises(NgramError, match=r"^NG-201: order 3 is outside 1\.\.2$") as excinfo:
        counter.good_turing(3)
    assert excinfo.value.code == "NG-201"
    with pytest.raises(NgramError, match=r"^NG-201: order 0 is outside 1\.\.2$"):
        counter.good_turing(0)


def test_counter_without_sentences_is_rejected_with_its_code():
    with pytest.raises(NgramError, match=r"^NG-202: no sentences counted yet$") as excinfo:
        NgramCounter(order=2).good_turing(1)
    assert excinfo.value.code == "NG-202"
