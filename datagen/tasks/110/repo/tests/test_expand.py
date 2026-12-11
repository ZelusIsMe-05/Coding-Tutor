import pytest

from asterism.wildcard import WildcardIndex


def make_index():
    index = WildcardIndex()
    index.add("a", "Informal notes on information retrieval")
    index.add("b", "Information for the infra team")
    index.add("c", "infra informal infos")
    index.add("d", "Information desk")
    return index


def test_terms_found_in_more_documents_come_first():
    assert make_index().expand("INFO*") == ["information", "informal", "infos"]


def test_frequency_ties_prefer_shorter_terms():
    assert make_index().expand("inf*") == ["information", "infra", "informal", "infos"]


def test_limit_keeps_only_the_best_terms():
    assert make_index().expand("inf*", limit=2) == ["information", "infra"]


def test_default_limit_is_five():
    index = WildcardIndex()
    index.add("x", "real reads reach rest")
    index.add("y", "real rest rent")
    index.add("z", "remit")
    assert index.expand("re*") == ["real", "rest", "rent", "reach", "reads"]


def test_unmatched_prefix_raises_the_index_error():
    with pytest.raises(WildcardIndex.NoExpansion):
        make_index().expand("zebra*")


def test_pattern_without_wildcard_is_rejected():
    with pytest.raises(ValueError):
        make_index().expand("inform")
