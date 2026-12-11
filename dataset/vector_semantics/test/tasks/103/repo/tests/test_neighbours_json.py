import json

import pytest

from firthian.space import SemanticSpace


def make_space():
    space = SemanticSpace()
    space.add("tea", [1, 0, 0, 0, 0])
    space.add("chai", [1, 15, 5, 2, 1])
    space.add("coffee", [3, 4, 0, 0, 0])
    space.add("cocoa", [0, 0, 0, 3, 4])
    space.add("milk", [0, 0, 0, 0, 2])
    return space


def test_neighbours_are_reported_in_thousandths():
    report = json.loads(make_space().neighbours_json(["tea"], k=2))
    assert report == {"missing": [], "neighbours": {"tea": [["coffee", 600], ["chai", 63]]}}


def test_half_thousandths_are_rounded_up():
    report = json.loads(make_space().neighbours_json(["milk", "cocoa"], k=2))
    assert report["neighbours"] == {
        "milk": [["cocoa", 800], ["chai", 63]],
        "cocoa": [["milk", 800], ["chai", 125]],
    }


def test_ties_are_ordered_alphabetically_and_k_caps_the_list():
    report = json.loads(make_space().neighbours_json(["tea"], k=10))
    assert report["neighbours"]["tea"] == [["coffee", 600], ["chai", 63], ["cocoa", 0], ["milk", 0]]


def test_unknown_and_repeated_queries():
    report = json.loads(make_space().neighbours_json(["tea", "kombucha", "tea", "milk", "mate"], k=1))
    assert report == {
        "missing": ["kombucha", "mate"],
        "neighbours": {"tea": [["coffee", 600]], "milk": [["cocoa", 800]]},
    }


def test_document_uses_sorted_keys_and_compact_separators():
    text = make_space().neighbours_json(["milk"], k=1)
    assert text == '{"missing":[],"neighbours":{"milk":[["cocoa",800]]}}'


def test_k_below_one_is_rejected():
    with pytest.raises(ValueError):
        make_space().neighbours_json(["tea"], k=0)
