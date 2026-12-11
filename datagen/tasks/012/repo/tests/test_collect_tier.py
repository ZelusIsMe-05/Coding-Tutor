import pytest

from tierline.segments import collect_tier


def seg(tier, label, start, end, *children):
    """A segment as read from a label file (times in the file's own units)."""
    node = {"tier": tier, "label": label, "start": start, "end": end}
    if children:
        node["children"] = list(children)
    return node


def sample_utterance():
    return seg(
        "utterance", "u1", 0, 8_000_000,
        seg("word", "the", 0, 1_200_000,
            seg("phone", "dh", 0, 450_000),
            seg("phone", "ah", 450_000, 1_200_000)),
        seg("word", "cat", 1_200_000, 4_500_000,
            seg("phone", "k", 1_200_000, 1_600_000),
            seg("phone", "ae", 1_600_000, 3_700_000),
            seg("phone", "t", 3_700_000, 4_500_000)),
        seg("word", "sat", 4_500_000, 8_000_000),
    )


def test_words_are_reported_in_milliseconds():
    assert collect_tier(sample_utterance(), "word") == [
        ("the", 0, 120),
        ("cat", 120, 450),
        ("sat", 450, 800),
    ]


def test_phones_are_collected_across_words_in_time_order():
    assert collect_tier(sample_utterance(), "phone") == [
        ("dh", 0, 45),
        ("ah", 45, 120),
        ("k", 120, 160),
        ("ae", 160, 370),
        ("t", 370, 450),
    ]


def test_boundaries_are_rounded_half_up_to_whole_milliseconds():
    tree = seg(
        "utterance", "u2", 0, 10_000_000,
        seg("word", "a", 6_225_000, 7_015_000),
        seg("word", "b", 7_015_000, 7_234_999),
    )
    assert collect_tier(tree, "word") == [("a", 623, 702), ("b", 702, 723)]


def test_segments_shorter_than_min_ms_are_left_out():
    assert collect_tier(sample_utterance(), "phone", min_ms=45) == [
        ("dh", 0, 45),
        ("ah", 45, 120),
        ("ae", 160, 370),
        ("t", 370, 450),
    ]


def test_root_tier_matches_and_unknown_tier_gives_empty_list():
    tree = sample_utterance()
    assert collect_tier(tree, "utterance") == [("u1", 0, 800)]
    assert collect_tier(tree, "syllable") == []


def test_segment_ending_before_it_starts_is_rejected():
    tree = seg("utterance", "u3", 0, 8_000_000, seg("word", "oops", 3_000_000, 2_000_000))
    with pytest.raises(ValueError):
        collect_tier(tree, "word")


def test_child_outside_its_parent_is_rejected():
    tree = seg(
        "utterance", "u4", 0, 8_000_000,
        seg("word", "cat", 1_200_000, 4_500_000,
            seg("phone", "k", 1_200_000, 5_000_000)),
    )
    with pytest.raises(ValueError):
        collect_tier(tree, "phone")


def test_negative_min_ms_is_rejected():
    with pytest.raises(ValueError):
        collect_tier(sample_utterance(), "word", min_ms=-1)
