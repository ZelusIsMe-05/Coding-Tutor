from rootstock.stripper import SuffixStripper


def test_suffix_is_removed_and_doubled_consonant_undone():
    stripper = SuffixStripper()
    assert stripper.stem_word("Hopping") == "hop"
    assert stripper.stem_word("falling") == "fall"
    assert stripper.stem_word("missed") == "miss"


def test_measure_guard_decides_not_word_length():
    stripper = SuffixStripper()
    assert stripper.stem_word("bring") == "bring"
    assert stripper.stem_word("seeing") == "seeing"
    assert stripper.stem_word("ups") == "up"


def test_replacement_rules_apply_only_to_long_enough_stems():
    stripper = SuffixStripper()
    assert stripper.stem_word("relational") == "relate"
    assert stripper.stem_word("national") == "national"
    assert stripper.stem_word("carries") == "carry"


def test_usage_counts_each_distinct_word_once():
    stripper = SuffixStripper()
    for word in ["running", "Running", "kindness", "jumped", "RUNNING", "jumping"]:
        stripper.stem_word(word)
    assert stripper.usage() == {"ing": 2, "ness": 1, "ed": 1}
    assert len(stripper) == 4


def test_unchanged_words_are_memoized_but_not_counted():
    stripper = SuffixStripper()
    assert stripper.stem_word("Bring") == "bring"
    assert stripper.stem_word("bring") == "bring"
    assert stripper.usage() == {}
    assert len(stripper) == 1


def test_custom_rules_prefer_the_longest_suffix():
    stripper = SuffixStripper(rules=[("ize", "", 1), ("ization", "ize", 1)])
    assert stripper.stem_word("organization") == "organize"
    assert stripper.stem_word("realize") == "real"
    assert stripper.usage() == {"ization": 1, "ize": 1}
