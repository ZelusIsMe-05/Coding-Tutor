from closeby.shortlist import Shortlist


def test_candidates_are_kept_best_first_with_jaro_winkler_scores():
    shortlist = Shortlist("martha")
    assert shortlist.offer("maria") is True
    assert shortlist.offer("marhta") is True
    assert shortlist.offer("marta") is True
    assert shortlist.scored() == [("marta", 0.9667), ("marhta", 0.9611), ("maria", 0.8756)]


def test_nearly_equal_scores_prefer_the_shorter_candidate():
    shortlist = Shortlist("martha")
    shortlist.offer("marthas")  # 0.9714
    shortlist.offer("marta")    # 0.9667: equal once rounded, and shorter
    assert list(shortlist) == ["marta", "marthas"]


def test_equal_scores_and_lengths_are_ordered_alphabetically_ignoring_case():
    shortlist = Shortlist("martha")
    shortlist.offer("Marth")
    shortlist.offer("marta")
    assert list(shortlist) == ["marta", "Marth"]


def test_full_shortlist_drops_its_worst_entry_and_rejects_weaker_candidates():
    shortlist = Shortlist("martha", capacity=2)
    assert shortlist.offer("maria") is True
    assert shortlist.offer("marhta") is True
    assert shortlist.offer("marta") is True    # pushes "maria" out
    assert shortlist.offer("artha") is False   # would only rank third
    assert list(shortlist) == ["marta", "marhta"]
    assert len(shortlist) == 2


def test_candidate_already_listed_in_another_case_is_not_added_again():
    shortlist = Shortlist("martha")
    assert shortlist.offer("Marta") is True
    assert shortlist.offer("MARTA") is False
    assert shortlist.scored() == [("Marta", 0.9667)]


def test_matching_ignores_case_and_keeps_the_original_spelling():
    shortlist = Shortlist("Martha")
    shortlist.offer("maria")
    shortlist.offer("MARHTA")
    assert shortlist.scored() == [("MARHTA", 0.9611), ("maria", 0.8756)]
