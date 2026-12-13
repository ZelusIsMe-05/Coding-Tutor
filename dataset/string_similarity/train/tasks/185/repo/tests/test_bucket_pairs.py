from sameness.pairs import PairJudge, Verdict


def test_pairs_fall_into_the_audited_default_bands():
    judge = PairJudge()
    result = judge.bucket_pairs([
        ("Kowalski", "KOWALSKY"),      # 1 - 1/8  = 0.875
        ("Jansson", "Janssen"),        # 1 - 1/7  = 0.857
        ("Ravensworth", "Ravenswood"), # 1 - 3/11 = 0.727
        ("Carlson", "Karlsen"),        # 1 - 2/7  = 0.714
    ])
    assert result == {
        Verdict.MATCH: [("Kowalski", "KOWALSKY")],
        Verdict.REVIEW: [("Jansson", "Janssen"), ("Ravensworth", "Ravenswood")],
        Verdict.DISTINCT: [("Carlson", "Karlsen")],
    }


def test_case_punctuation_and_spacing_are_ignored_but_pairs_are_kept_as_given():
    judge = PairJudge()
    result = judge.bucket_pairs([("Northwind Ltd.", "northwind   LTD")])
    assert result[Verdict.MATCH] == [("Northwind Ltd.", "northwind   LTD")]
    assert result[Verdict.REVIEW] == []
    assert result[Verdict.DISTINCT] == []


def test_each_bucket_lists_the_most_similar_pair_first():
    judge = PairJudge()
    result = judge.bucket_pairs([
        ("Ravensworth", "Ravenswood"),
        ("Kowalski", "Kowalsky"),
        ("Jansson", "Janssen"),
        ("Northwind Ltd", "NORTHWIND LTD"),
    ])
    assert result[Verdict.MATCH] == [("Northwind Ltd", "NORTHWIND LTD"), ("Kowalski", "Kowalsky")]
    assert result[Verdict.REVIEW] == [("Jansson", "Janssen"), ("Ravensworth", "Ravenswood")]


def test_equal_scores_keep_their_input_order():
    judge = PairJudge()
    result = judge.bucket_pairs([("Nilsson", "Nilssen"), ("Hansson", "Hanssen")])
    assert result[Verdict.REVIEW] == [("Nilsson", "Nilssen"), ("Hansson", "Hanssen")]


def test_floors_come_from_the_judge_configuration():
    judge = PairJudge(match_floor=0.7, review_floor=0.5)
    result = judge.bucket_pairs([("Carlson", "Karlsen"), ("Smith", "Smythe")])
    assert result == {
        Verdict.MATCH: [("Carlson", "Karlsen")],
        Verdict.REVIEW: [("Smith", "Smythe")],
        Verdict.DISTINCT: [],
    }


def test_a_score_equal_to_a_floor_reaches_that_band():
    judge = PairJudge(match_floor=0.875, review_floor=0.75)
    result = judge.bucket_pairs([("Ross", "Rose"), ("Kowalski", "Kowalsky")])
    assert result[Verdict.MATCH] == [("Kowalski", "Kowalsky")]
    assert result[Verdict.REVIEW] == [("Ross", "Rose")]


def test_empty_input_still_has_every_verdict_in_order():
    result = PairJudge().bucket_pairs([])
    assert list(result) == [Verdict.MATCH, Verdict.REVIEW, Verdict.DISTINCT]
    assert all(found == [] for found in result.values())
