import itertools
import math

import pytest

from spoor.hmm import HmmTagger, TaggerError, UntrainedTaggerError

CORPUS = """
the/DET dog/NOUN
a/DET cat/NOUN
dogs/NOUN
"""

# With k = 1 the corpus above gives (boundary at both ends, 2 tags + boundary = 3 outcomes,
# vocabulary of 5 words + 1 spare slot):
#   P(DET|start) = 3/6   P(NOUN|start) = 2/6
#   P(DET|DET) = 1/5     P(NOUN|DET) = 3/5     P(end|DET) = 1/5
#   P(DET|NOUN) = 1/6    P(NOUN|NOUN) = 1/6    P(end|NOUN) = 4/6
#   P(the|DET) = P(a|DET) = 2/8, any other word given DET = 1/8
#   P(dog|NOUN) = P(cat|NOUN) = P(dogs|NOUN) = 2/9, any other word given NOUN = 1/9


def make_tagger():
    return HmmTagger.from_tagged_text(CORPUS, k=1.0)


def test_two_words_sum_over_every_tagging():
    paths = [
        1 / 2 * 1 / 4 * 1 / 5 * 1 / 8 * 1 / 5,  # DET DET
        1 / 2 * 1 / 4 * 3 / 5 * 2 / 9 * 2 / 3,  # DET NOUN
        1 / 3 * 1 / 9 * 1 / 6 * 1 / 8 * 1 / 5,  # NOUN DET
        1 / 3 * 1 / 9 * 1 / 6 * 2 / 9 * 2 / 3,  # NOUN NOUN
    ]
    assert make_tagger().sentence_logprob(["The", "dog"]) == pytest.approx(math.log(sum(paths)))


def test_single_word_includes_the_closing_boundary():
    expected = math.log(1 / 2 * 1 / 8 * 1 / 5 + 1 / 3 * 2 / 9 * 2 / 3)
    assert make_tagger().sentence_logprob(["dogs"]) == pytest.approx(expected)


def test_unseen_words_use_the_smoothed_estimates():
    paths = [
        1 / 2 * 1 / 4 * 1 / 5 * 1 / 8 * 1 / 5,  # DET DET
        1 / 2 * 1 / 4 * 3 / 5 * 1 / 9 * 2 / 3,  # DET NOUN
        1 / 3 * 1 / 9 * 1 / 6 * 1 / 8 * 1 / 5,  # NOUN DET
        1 / 3 * 1 / 9 * 1 / 6 * 1 / 9 * 2 / 3,  # NOUN NOUN
    ]
    assert make_tagger().sentence_logprob(["a", "fish"]) == pytest.approx(math.log(sum(paths)))


def test_matches_the_sum_of_joint_probabilities_over_all_taggings():
    tagger = HmmTagger.from_tagged_text(CORPUS + "the/DET old/ADJ dog/NOUN barks/VERB\n")
    words = ["the", "old", "cat", "barks"]
    total = sum(
        math.exp(tagger.joint_logprob(words, tags))
        for tags in itertools.product(tagger.tags, repeat=len(words))
    )
    assert tagger.sentence_logprob(words) == pytest.approx(math.log(total))


def test_untrained_tagger_raises_the_tagger_error():
    with pytest.raises(UntrainedTaggerError) as excinfo:
        HmmTagger().sentence_logprob(["dog"])
    assert isinstance(excinfo.value, TaggerError)


def test_empty_sentence_is_a_value_error():
    with pytest.raises(ValueError):
        make_tagger().sentence_logprob([])
