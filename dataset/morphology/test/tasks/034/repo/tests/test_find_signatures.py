from suffixer.induce import SuffixInducer

SHORT_AND_LONG = ["cat", "cats", "hat", "hats", "talk", "talks", "walk", "walks"]


def test_regular_verbs_share_one_signature():
    words = ["walk", "walks", "walked", "jump", "jumps", "jumped"]
    assert SuffixInducer().find_signatures(words) == {("", "ed", "s"): ["jump", "walk"]}


def test_default_minimum_stem_rules_out_short_stems():
    assert SuffixInducer().find_signatures(SHORT_AND_LONG) == {("", "s"): ["talk", "walk"]}


def test_minimum_stem_length_comes_from_the_inducer():
    assert SuffixInducer(min_stem=3).find_signatures(SHORT_AND_LONG) == {
        ("", "s"): ["cat", "hat", "talk", "walk"],
        ("k", "ks"): ["tal", "wal"],
    }


def test_every_shared_cut_point_yields_a_signature():
    words = ["connect", "connects", "connected", "connecting",
             "direct", "directs", "directed", "directing"]
    assert SuffixInducer().find_signatures(words) == {
        ("", "ed", "ing", "s"): ["connect", "direct"],
        ("ct", "cted", "cting", "cts"): ["conne", "dire"],
        ("t", "ted", "ting", "ts"): ["connec", "direc"],
    }


def test_case_repeats_and_non_alphabetic_words_are_normalized():
    words = ["Rest", "RESTS", "rested", "rests", " test ", "tests", "tested", "test2", "re-test"]
    assert SuffixInducer().find_signatures(words) == {("", "ed", "s"): ["rest", "test"]}


def test_signature_of_a_single_stem_is_dropped():
    words = ["walk", "walks", "jump", "jumped"]
    assert SuffixInducer().find_signatures(words) == {}
