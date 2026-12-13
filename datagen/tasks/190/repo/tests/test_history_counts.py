from collections import Counter

import pytest

from nametag.hmm import START, STOP, history_counts
from nametag.tagsets import UnknownTagset


def test_bigram_histories_include_sentence_boundaries():
    counts = history_counts([[("the", "DET"), ("dog", "NOUN"), ("barks", "VERB")]])
    assert counts == Counter({
        ((START,), "DET"): 1,
        (("DET",), "NOUN"): 1,
        (("NOUN",), "VERB"): 1,
        (("VERB",), STOP): 1,
    })


def test_trigram_histories_are_padded_with_two_start_symbols():
    counts = history_counts([[("time", "NOUN"), ("flies", "VERB")]], order=3)
    assert counts == Counter({
        ((START, START), "NOUN"): 1,
        ((START, "NOUN"), "VERB"): 1,
        (("NOUN", "VERB"), STOP): 1,
    })


def test_penn_alias_coarsens_tags_and_counts_accumulate():
    sentences = [
        [("Dogs", "NNS"), ("bark", "VBP")],
        [("Cats", "nns"), ("sleep", "VBP"), (".", ".")],
    ]
    counts = history_counts(sentences, tagset=" Penn ")
    assert counts[((START,), "NOUN")] == 2
    assert counts[(("NOUN",), "VERB")] == 2
    assert counts[(("VERB",), STOP)] == 1
    assert counts[(("VERB",), "PUNCT")] == 1
    assert counts[(("PUNCT",), STOP)] == 1
    assert sum(counts.values()) == 7


def test_slash_strings_are_split_on_the_last_slash():
    counts = history_counts([["1/2/CD", "cup/NN"]], tagset="ptb")
    assert counts == Counter({
        ((START,), "NUM"): 1,
        (("NUM",), "NOUN"): 1,
        (("NOUN",), STOP): 1,
    })


def test_tags_unknown_to_the_tagset_fall_back():
    counts = history_counts([[("uh", "UH"), ("@@", "XYZ")]], tagset="ptb")
    assert counts == Counter({
        ((START,), "INTJ"): 1,
        (("INTJ",), "X"): 1,
        (("X",), STOP): 1,
    })


def test_unigram_order_skips_empty_sentences():
    counts = history_counts([[], [("hi", "intj")], []], order=1)
    assert counts == Counter({((), "INTJ"): 1, ((), STOP): 1})


def test_unknown_tagset_raises_the_registry_error():
    with pytest.raises(UnknownTagset):
        history_counts([[("a", "DT")]], tagset="brown")


def test_order_below_one_is_rejected():
    with pytest.raises(ValueError):
        history_counts([[("a", "DET")]], order=0)
