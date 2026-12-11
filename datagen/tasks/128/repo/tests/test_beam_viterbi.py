from wayfarer.decode import Decoding, beam_viterbi
from wayfarer.models import CountHmm, TableScorer


def sentence_scorer():
    return TableScorer(
        tagset=("DET", "NOUN", "VERB"),
        start={"DET": -1.0, "NOUN": -2.0, "VERB": -3.0},
        transitions={
            ("DET", "DET"): -4.0, ("DET", "NOUN"): -0.5, ("DET", "VERB"): -3.0,
            ("NOUN", "DET"): -3.0, ("NOUN", "NOUN"): -2.0, ("NOUN", "VERB"): -1.0,
            ("VERB", "DET"): -1.0, ("VERB", "NOUN"): -2.0, ("VERB", "VERB"): -3.0,
        },
        emissions={
            ("DET", "the"): -0.5, ("NOUN", "the"): -4.0, ("VERB", "the"): -4.5,
            ("DET", "dog"): -5.0, ("NOUN", "dog"): -1.0, ("VERB", "dog"): -2.0,
            ("DET", "barks"): -6.0, ("NOUN", "barks"): -2.0, ("VERB", "barks"): -1.0,
        },
    )


def ambiguity_scorer(gap):
    # 'saw' as a VERB trails 'saw' as a NOUN by `gap` but leads to the best full path.
    return TableScorer(
        tagset=("NOUN", "VERB"),
        start={"NOUN": 0.0, "VERB": 0.0},
        transitions={
            ("NOUN", "NOUN"): -8.0, ("NOUN", "VERB"): -8.0,
            ("VERB", "NOUN"): -0.5, ("VERB", "VERB"): -9.0,
        },
        emissions={
            ("NOUN", "saw"): -1.0, ("VERB", "saw"): -1.0 - gap,
            ("NOUN", "ducks"): -1.0, ("VERB", "ducks"): -1.0,
        },
    )


def test_best_path_score_and_pruned_count_on_a_short_sentence():
    result = beam_viterbi(sentence_scorer(), ["the", "dog", "barks"])
    assert result == Decoding(tags=("DET", "NOUN", "VERB"), score=-5.0, pruned=3)


def test_hypothesis_inside_the_margin_survives_and_wins():
    result = beam_viterbi(ambiguity_scorer(4.25), ["saw", "ducks"])
    assert result == Decoding(tags=("VERB", "NOUN"), score=-6.75, pruned=0)


def test_hypothesis_beyond_the_margin_is_pruned_even_if_it_would_win():
    result = beam_viterbi(ambiguity_scorer(4.75), ["saw", "ducks"])
    assert result == Decoding(tags=("NOUN", "NOUN"), score=-10.0, pruned=1)


def test_last_position_is_pruned_and_counted_too():
    result = beam_viterbi(ambiguity_scorer(4.75), ["saw"])
    assert result == Decoding(tags=("NOUN",), score=-1.0, pruned=1)


def test_ties_go_to_the_tag_listed_first():
    def scorer(tagset):
        return TableScorer(
            tagset=tagset,
            start={"ADJ": 0.0, "NOUN": 0.0},
            transitions={(a, b): -1.0 for a in tagset for b in tagset},
            emissions={("ADJ", "old"): -1.0, ("NOUN", "old"): -1.0,
                       ("ADJ", "boats"): -3.0, ("NOUN", "boats"): -1.0},
        )

    words = ["old", "boats"]
    assert beam_viterbi(scorer(("ADJ", "NOUN")), words) == Decoding(("ADJ", "NOUN"), -3.0, 0)
    assert beam_viterbi(scorer(("NOUN", "ADJ")), words) == Decoding(("NOUN", "NOUN"), -3.0, 0)


def test_empty_sentence_gives_an_empty_decoding():
    assert beam_viterbi(sentence_scorer(), []) == Decoding(tags=(), score=0.0, pruned=0)


def test_works_with_a_trained_hmm():
    hmm = CountHmm(k=0.5)
    hmm.observe([("The", "DET"), ("dog", "NOUN"), ("barks", "VERB")])
    hmm.observe([("the", "DET"), ("cat", "NOUN"), ("sleeps", "VERB")])
    assert beam_viterbi(hmm, ["the", "Cat", "barks"]).tags == ("DET", "NOUN", "VERB")
