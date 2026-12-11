from chirptok.hashtags import Segment, SegmentKind, expand_hashtags

WORD = SegmentKind.WORD
NUMBER = SegmentKind.NUMBER
UNKNOWN = SegmentKind.UNKNOWN

COUNTS = {
    "big": 100, "data": 100, "rocks": 10,
    "now": 1000, "here": 1000, "no": 1000, "where": 1000, "nowhere": 10,
    "i": 1000, "love": 100, "nyc": 10, "marathon": 10,
}


def test_case_changes_and_digits_cut_the_body():
    result = expand_hashtags("Loving #BigData2024Rocks today", COUNTS)
    assert result == {
        "#BigData2024Rocks": [
            Segment("big", WORD), Segment("data", WORD),
            Segment("2024", NUMBER), Segment("rocks", WORD),
        ]
    }


def test_acronym_stays_together_before_capitalized_word():
    result = expand_hashtags("#NYCMarathon", COUNTS)
    assert result == {"#NYCMarathon": [Segment("nyc", WORD), Segment("marathon", WORD)]}


def test_lowercase_run_prefers_one_long_known_word():
    # nowhere: 49 + log10(10) = 50 beats no+where (35) and now+here (31).
    result = expand_hashtags("#nowhere", COUNTS)
    assert result == {"#nowhere": [Segment("nowhere", WORD)]}


def test_unknown_letters_stay_in_one_piece():
    # love + xyzzy: 18 - 11 = 7 beats love + x + yzzy (6) and one unknown run (-19).
    result = expand_hashtags("#lovexyzzy", COUNTS)
    assert result == {"#lovexyzzy": [Segment("love", WORD), Segment("xyzzy", UNKNOWN)]}


def test_only_real_hashtags_are_expanded():
    post = "Run #1 of #2024 starts now, mail run#club or follow #i_love_nyc"
    result = expand_hashtags(post, COUNTS)
    assert result == {"#i_love_nyc": [Segment("i", WORD), Segment("love", WORD), Segment("nyc", WORD)]}


def test_each_hashtag_is_expanded_once_in_order():
    result = expand_hashtags("#NowHere and #nowhere, again #NowHere", COUNTS)
    assert list(result) == ["#NowHere", "#nowhere"]
    assert result["#NowHere"] == [Segment("now", WORD), Segment("here", WORD)]
    assert result["#nowhere"] == [Segment("nowhere", WORD)]


def test_post_without_hashtags_gives_empty_dict():
    assert expand_hashtags("no tags here, just #2024 and a#b", COUNTS) == {}
