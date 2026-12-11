from collections import Counter

import pytest

from holdback.corpus import LabeledCorpus

PAIRS = [
    ("Great plot and brilliant acting", "pos"),
    ("Dull, slow and far too long", "neg"),
    ("Charming cast, lovely soundtrack", "pos"),
    ("I walked out after an hour", "neg"),
    ("An instant classic", "pos"),
    ("Wooden dialogue and a silly ending", "neg"),
]


def training_texts(corpus):
    return [example.text for example in corpus.training_examples()]


def test_withheld_examples_follow_the_stable_split_order():
    corpus = LabeledCorpus(PAIRS)
    with corpus.withhold(3) as test:
        assert [example.text for example in test] == [
            "An instant classic",
            "I walked out after an hour",
            "Dull, slow and far too long",
        ]
        assert [example.label for example in test] == ["pos", "neg", "neg"]


def test_withheld_examples_leave_the_training_view_inside_the_block():
    corpus = LabeledCorpus(PAIRS)
    with corpus.withhold(2):
        assert training_texts(corpus) == [
            "Great plot and brilliant acting",
            "Dull, slow and far too long",
            "Charming cast, lovely soundtrack",
            "Wooden dialogue and a silly ending",
        ]
        assert corpus.label_counts() == Counter({"pos": 2, "neg": 2})


def test_examples_return_to_training_after_the_block():
    corpus = LabeledCorpus(PAIRS)
    with corpus.withhold(4):
        pass
    assert training_texts(corpus) == [text for text, _ in PAIRS]


def test_examples_return_even_when_the_block_raises():
    corpus = LabeledCorpus(PAIRS)
    with pytest.raises(RuntimeError):
        with corpus.withhold(4):
            raise RuntimeError("evaluation crashed")
    assert training_texts(corpus) == [text for text, _ in PAIRS]


def test_choice_ignores_insertion_order_case_and_spacing():
    variants = [
        ("WOODEN dialogue and a silly ending", "neg"),
        ("an  instant   Classic", "pos"),
        ("I walked out after an HOUR", "neg"),
        ("charming cast, lovely soundtrack", "pos"),
        ("Dull, slow and far too long ", "neg"),
        ("Great Plot and Brilliant Acting", "pos"),
    ]
    corpus = LabeledCorpus(variants)
    with corpus.withhold(2) as test:
        assert [example.text for example in test] == ["an  instant   Classic", "I walked out after an HOUR"]


def test_nested_block_withholds_only_remaining_training_examples():
    corpus = LabeledCorpus(PAIRS)
    with corpus.withhold(2):
        with corpus.withhold(2) as inner:
            assert [example.text for example in inner] == [
                "Dull, slow and far too long",
                "Charming cast, lovely soundtrack",
            ]
            assert training_texts(corpus) == [
                "Great plot and brilliant acting",
                "Wooden dialogue and a silly ending",
            ]
        assert training_texts(corpus) == [
            "Great plot and brilliant acting",
            "Dull, slow and far too long",
            "Charming cast, lovely soundtrack",
            "Wooden dialogue and a silly ending",
        ]
    assert len(corpus.training_examples()) == 6


def test_count_outside_the_training_size_is_rejected():
    corpus = LabeledCorpus(PAIRS)
    with pytest.raises(ValueError):
        with corpus.withhold(7):
            pass
    with pytest.raises(ValueError):
        with corpus.withhold(-1):
            pass
    assert training_texts(corpus) == [text for text, _ in PAIRS]
