import pytest

from thesaurex.graph import RelatednessGraph

# All vectors have length 5, so every cosine is dot / 25.
PETS = {
    "cat": (4, 3, 0),
    "kitten": (3, 4, 0),
    "dog": (5, 0, 0),
    "puppy": (4, 0, 3),
    "car": (0, 0, 5),
}


def test_tree_follows_the_most_similar_words():
    graph = RelatednessGraph(PETS, fanout=2)
    tree = graph.expand_related("cat", depth=2, min_points=60)
    assert tree == {"kitten": {"dog": {}, "puppy": {}}, "dog": {"puppy": {}, "kitten": {}}}
    assert list(tree) == ["kitten", "dog"]
    assert list(tree["dog"]) == ["puppy", "kitten"]


def test_threshold_is_measured_in_similarity_points():
    # cosine(sun, moon) = 0.28 -> 64 points; cosine(sun, rock) = 0 -> 50 points
    graph = RelatednessGraph({"sun": (25, 0, 0), "moon": (7, 24, 0), "rock": (0, 0, 25)})
    assert graph.expand_related("sun", depth=1, min_points=60) == {"moon": {}}
    assert graph.expand_related("sun", depth=1, min_points=65) == {}
    assert graph.expand_related("sun", depth=1, min_points=50) == {"moon": {}, "rock": {}}


def test_fanout_limits_children_and_maximum_depth_is_allowed():
    graph = RelatednessGraph(PETS, fanout=1)
    assert graph.expand_related("cat", depth=3, min_points=60) == {"kitten": {"dog": {"puppy": {}}}}


def test_multiword_root_is_folded_before_excluding_the_path():
    graph = RelatednessGraph(
        {"New York": (4, 3, 0), "Big-Apple": (3, 4, 0), "Boston": (5, 0, 0), "pasta": (0, 0, 5)},
        fanout=2,
    )
    tree = graph.expand_related("  new YORK ", depth=2, min_points=60)
    assert tree == {"big_apple": {"boston": {}}, "boston": {"big_apple": {}}}


def test_depth_outside_the_allowed_range_is_rejected():
    graph = RelatednessGraph(PETS)
    with pytest.raises(ValueError):
        graph.expand_related("cat", depth=0)
    with pytest.raises(ValueError):
        graph.expand_related("cat", depth=4)


def test_unknown_root_raises_key_error():
    graph = RelatednessGraph(PETS)
    with pytest.raises(KeyError):
        graph.expand_related("zebra", depth=1)
