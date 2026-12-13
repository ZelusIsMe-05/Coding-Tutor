from collections import Counter

import pytest

from cairn.gazetteer import Gazetteer, overlay_gazetteer


def places():
    return Gazetteer({
        "New York": "loc",
        "New York Times": "org",
        "York": "loc",
        "Paris": "loc",
        "U.S.": "loc",
    })


def test_longest_entry_is_written_as_a_bio_chunk():
    tokens = ["She", "reads", "the", "New", "York", "Times", "daily"]
    assert overlay_gazetteer(tokens, ["O"] * 7, places()) == [
        "O", "O", "O", "B-ORG", "I-ORG", "I-ORG", "O"]


def test_matches_must_end_inside_the_untagged_stretch():
    tokens = ["the", "New", "York", "Times", "reported"]
    tags = ["O", "O", "O", "B-MISC", "O"]
    assert overlay_gazetteer(tokens, tags, places()) == ["O", "B-LOC", "I-LOC", "B-MISC", "O"]


def test_model_chunks_are_never_changed():
    tokens = ["Paris", "Hilton", "visited", "Paris"]
    tags = ["B-PER", "I-PER", "O", "O"]
    assert overlay_gazetteer(tokens, tags, places()) == ["B-PER", "I-PER", "O", "B-LOC"]


def test_lookup_uses_the_gazetteer_normalization():
    tokens = ["flights", "from", "PARIS", "to", "the", "u.s.", "."]
    assert overlay_gazetteer(tokens, ["O"] * 7, places()) == [
        "O", "O", "B-LOC", "O", "O", "B-LOC", "O"]


def test_usage_statistics_count_only_the_written_chunks():
    gazetteer = places()
    overlay_gazetteer(["Paris", "and", "New", "York"], ["B-LOC", "O", "O", "O"], gazetteer)
    overlay_gazetteer(["paris", "in", "new", "york", "city"], ["O"] * 5, gazetteer)
    overlay_gazetteer(["the", "New", "York", "Times", "said"], ["O", "O", "O", "B-ORG", "O"], gazetteer)
    assert gazetteer.hits == Counter({"new york": 3, "paris": 1})


def test_input_is_left_alone_and_lengths_must_agree():
    tags = ["O", "O"]
    assert overlay_gazetteer(["New", "York"], tags, places()) == ["B-LOC", "I-LOC"]
    assert tags == ["O", "O"]
    with pytest.raises(ValueError):
        overlay_gazetteer(["New"], ["O", "O"], places())


def test_merged_gazetteers_contribute_entries_from_both_sides():
    combined = Gazetteer({"Ada Lovelace": "per"}) + places()
    tokens = ["Ada", "Lovelace", "left", "York"]
    assert overlay_gazetteer(tokens, ["O"] * 4, combined) == ["B-PER", "I-PER", "O", "B-LOC"]
