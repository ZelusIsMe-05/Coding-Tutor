import pytest

from chunkwise.hmm import HmmTagger, train_tagger

SENTENCES = [
    [("They", "PRON"), ("run", "VERB"), ("fast", "ADV")],
    [("A", "DET"), ("run", "NOUN"), ("helps", "VERB")],
    [("Fast", "ADJ"), ("cars", "NOUN"), ("run", "VERB")],
    [("They", "PRON"), ("book", "VERB"), ("a", "DET"), ("book", "NOUN")],
    [("The", "DET"), ("fast", "NOUN"), ("ends", "VERB")],
    [("Book", "NOUN"), ("sales", "NOUN"), ("run", "NOUN")],
]


def test_words_are_grouped_by_their_tag_set():
    tagger = train_tagger(SENTENCES)
    assert tagger.ambiguity_classes() == {
        ("NOUN", "VERB"): ["book", "run"],
        ("ADJ", "ADV", "NOUN"): ["fast"],
    }


def test_larger_classes_come_first():
    tagger = train_tagger(SENTENCES)
    assert list(tagger.ambiguity_classes()) == [("NOUN", "VERB"), ("ADJ", "ADV", "NOUN")]


def test_min_count_ignores_rare_tag_uses():
    # run: VERB x2, NOUN x2; book: NOUN x2 but VERB only once; fast: three tags once each
    tagger = train_tagger(SENTENCES)
    assert tagger.ambiguity_classes(min_count=2) == {("NOUN", "VERB"): ["run"]}
    assert tagger.ambiguity_classes(min_count=3) == {}


def test_equal_sized_classes_are_ordered_by_tag_tuple():
    tagger = HmmTagger().train([
        [("light", "ADJ"), ("round", "NOUN")],
        [("light", "NOUN"), ("round", "ADJ")],
        [("round", "ADV")],
    ])
    result = tagger.ambiguity_classes()
    assert list(result.items()) == [(("ADJ", "ADV", "NOUN"), ["round"]), (("ADJ", "NOUN"), ["light"])]


def test_words_keep_the_form_stored_by_training():
    tagger = train_tagger(SENTENCES, lowercase=False)
    assert tagger.ambiguity_classes() == {
        ("NOUN", "VERB"): ["book", "run"],
        ("ADV", "NOUN"): ["fast"],
    }


def test_untrained_or_unambiguous_tagger_gives_empty_dict():
    assert HmmTagger().ambiguity_classes() == {}
    tagger = train_tagger([[("dogs", "NOUN"), ("bark", "VERB")], [("cats", "NOUN"), ("bark", "VERB")]])
    assert tagger.ambiguity_classes() == {}


def test_min_count_below_one_is_rejected():
    tagger = train_tagger(SENTENCES)
    with pytest.raises(ValueError):
        tagger.ambiguity_classes(min_count=0)
