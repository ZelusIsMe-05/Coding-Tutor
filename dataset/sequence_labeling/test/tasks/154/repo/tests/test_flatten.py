from jostle.mentions import CandidatePool, Mention


def test_disjoint_candidates_are_kept_in_text_order():
    pool = CandidatePool()
    pool.add(5, 7, "LOC", 0.6)
    pool.add(0, 2, "PER", 0.9)
    assert pool.flatten() == [Mention(0, 2, "PER", 0.9), Mention(5, 7, "LOC", 0.6)]


def test_higher_score_wins_an_overlap():
    pool = CandidatePool()
    pool.add(0, 3, "ORG", 0.7)
    pool.add(2, 4, "PER", 0.95)
    assert pool.flatten() == [Mention(2, 4, "PER", 0.95)]


def test_equal_scores_prefer_the_longer_span():
    pool = CandidatePool()
    pool.add(0, 2, "PER", 0.8)
    pool.add(1, 4, "ORG", 0.8)
    pool.add(4, 5, "LOC", 0.8)
    assert pool.flatten() == [Mention(1, 4, "ORG", 0.8), Mention(4, 5, "LOC", 0.8)]


def test_equal_score_and_length_prefer_the_earlier_start():
    pool = CandidatePool()
    pool.add(3, 5, "ORG", 0.7)
    pool.add(2, 4, "LOC", 0.7)
    assert pool.flatten() == [Mention(2, 4, "LOC", 0.7)]


def test_identical_spans_are_settled_by_label():
    pool = CandidatePool()
    pool.add(6, 8, "PER", 0.7)
    pool.add(6, 8, "MISC", 0.7)
    assert pool.flatten() == [Mention(6, 8, "MISC", 0.7)]


def test_candidates_below_threshold_do_not_take_part():
    pool = CandidatePool(threshold=0.5)
    pool.add(0, 3, "ORG", 0.45)
    pool.add(1, 2, "PER", 0.6)
    pool.add(5, 6, "LOC", 0.3)
    assert pool.flatten() == [Mention(1, 2, "PER", 0.6)]


def test_threshold_changes_apply_to_later_calls():
    pool = CandidatePool()
    pool.add(0, 2, "PER", 0.9)
    pool.add(3, 4, "LOC", 0.85)
    pool.add(1, 3, "ORG", 0.4)
    pool.threshold = 0.9
    assert pool.flatten() == [Mention(0, 2, "PER", 0.9)]
    pool.threshold = 0.0
    assert pool.flatten() == [Mention(0, 2, "PER", 0.9), Mention(3, 4, "LOC", 0.85)]


def test_pool_without_qualifying_candidates_gives_no_mentions():
    pool = CandidatePool(threshold=0.8)
    assert pool.flatten() == []
    pool.add(0, 1, "PER", 0.5)
    assert pool.flatten() == []
