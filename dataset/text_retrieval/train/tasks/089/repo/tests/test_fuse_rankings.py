import pytest

from lookout.fusion import (
    DuplicateHit,
    KeywordRetriever,
    RecencyRetriever,
    Retriever,
    fuse_rankings,
)


class Canned(Retriever):
    """Retriever with a fixed ranking that records every request it receives."""

    def __init__(self, docs, weight=1.0):
        super().__init__(weight)
        self.docs = list(docs)
        self.requests = []

    def ranking(self, query, depth):
        self.requests.append((query, depth))
        return self.docs[:depth]


def assert_results(actual, expected):
    assert [doc_id for doc_id, _ in actual] == [doc_id for doc_id, _ in expected]
    assert [score for _, score in actual] == pytest.approx([score for _, score in expected])


def test_reciprocal_rank_votes_are_summed_across_retrievers():
    first = Canned(["d1", "d2", "d3"])
    second = Canned(["d3", "d1"])
    assert_results(
        fuse_rankings("q", [first, second]),
        [("d1", 1 / 61 + 1 / 62), ("d3", 1 / 63 + 1 / 61), ("d2", 1 / 62)],
    )


def test_retriever_weight_scales_its_votes():
    light = Canned(["d1", "d2"], weight=1.0)
    heavy = Canned(["d2", "d1"], weight=3.0)
    assert_results(
        fuse_rankings("q", [light, heavy], k=10),
        [("d2", 1 / 12 + 3 / 11), ("d1", 1 / 11 + 3 / 12)],
    )


def test_each_retriever_receives_the_query_and_depth():
    first = Canned(["d1", "d2", "d3"])
    second = Canned(["d4"])
    result = fuse_rankings("cheap flights", [first, second], depth=2)
    assert first.requests == [("cheap flights", 2)]
    assert second.requests == [("cheap flights", 2)]
    assert [doc_id for doc_id, _ in result] == ["d1", "d4", "d2"]


def test_muted_retriever_is_not_queried():
    muted = Canned(["x1", "x2"], weight=0.0)
    live = Canned(["d1"])
    assert_results(fuse_rankings("q", [muted, live]), [("d1", 1 / 61)])
    assert muted.requests == []


def test_ties_are_broken_by_document_id_and_limit_cuts():
    first = Canned(["b", "x"])
    second = Canned(["a", "y"])
    result = fuse_rankings("q", [first, second], limit=3)
    assert [doc_id for doc_id, _ in result] == ["a", "b", "x"]


def test_document_listed_twice_by_one_retriever_raises_duplicate_hit():
    faulty = Canned(["d1", "d2", "d1"])
    with pytest.raises(DuplicateHit) as excinfo:
        fuse_rankings("q", [Canned(["d1"]), faulty])
    assert excinfo.value.doc_id == "d1"


def test_limit_below_one_is_rejected():
    with pytest.raises(ValueError):
        fuse_rankings("q", [Canned(["d1"])], limit=0)


def test_fuses_keyword_and_recency_retrievers():
    keyword = KeywordRetriever({
        "a": "Solar panel prices",
        "b": "Panel discussion",
        "c": "Solar wind",
        "d": "Garden tools",
    })
    recency = RecencyRetriever({
        "a": (2019, "Solar panel prices"),
        "b": (2023, "Panel discussion"),
        "c": (2021, "Solar wind"),
        "d": (2024, "Garden tools"),
    })
    assert_results(
        fuse_rankings("solar panel", [keyword, recency]),
        [("b", 1 / 62 + 1 / 61), ("a", 1 / 61 + 1 / 63), ("c", 1 / 63 + 1 / 62)],
    )
