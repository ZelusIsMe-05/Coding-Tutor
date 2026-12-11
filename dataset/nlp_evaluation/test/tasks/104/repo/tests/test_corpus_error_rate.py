import pytest

from yardstick.errorrate import CorpusErrors, corpus_error_rate


def test_fillers_hyphens_and_punctuation_are_not_scored():
    result = corpus_error_rate(["Uh, the well-known cat sat."], ["The well known cat sat"])
    assert result == CorpusErrors(hits=5, substitutions=0, deletions=0, insertions=0, utterances=1, rate=0.0)


def test_rate_is_bounded_and_computed_from_pooled_counts():
    hypotheses = ["the cat sat on the mat", "hello there friend"]
    references = ["the cat sat", "hello there"]
    result = corpus_error_rate(hypotheses, references)
    assert result == CorpusErrors(hits=5, substitutions=0, deletions=0, insertions=4, utterances=2, rate=0.4444)


def test_alignment_prefers_a_deletion_and_insertion_over_two_substitutions():
    result = corpus_error_rate(["cat nap"], ["black cat"])
    assert result == CorpusErrors(hits=1, substitutions=0, deletions=1, insertions=1, utterances=1, rate=0.6667)


def test_char_unit_scores_only_letters_and_digits():
    result = corpus_error_rate(["its red hat"], ["It's red-hot!"], unit="char")
    assert result == CorpusErrors(hits=8, substitutions=1, deletions=0, insertions=0, utterances=1, rate=0.1111)


def test_corpus_with_nothing_left_to_score_has_zero_rate():
    assert corpus_error_rate([], []) == CorpusErrors(0, 0, 0, 0, 0, 0.0)
    assert corpus_error_rate(["", "um"], ["Uh...", "hmm"]) == CorpusErrors(0, 0, 0, 0, 2, 0.0)


def test_invalid_input_is_rejected():
    with pytest.raises(ValueError):
        corpus_error_rate(["a b"], ["a b", "c"])
    with pytest.raises(ValueError):
        corpus_error_rate(["a b"], ["a b"], unit="phone")
