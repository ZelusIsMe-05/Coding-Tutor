import pytest

from trawler.index import InvertedIndex
from trawler.search import gather_hits

CATALOG = [
    ("enamel-kettle", "Enamel kettle, chipped lid"),
    ("kettle-stand", "Kettle stand for a camping kettle, folding steel legs, rust"),
    ("copper-kettle", "Copper kettle with wooden handle"),
    ("copper-tray", "Hammered copper serving tray"),
    ("skillet", "Cast iron skillet"),
    ("steamer", "Bamboo steamer baskets"),
    ("teapot", "Glass teapot"),
]


def build_index():
    index = InvertedIndex()
    for doc_id, text in CATALOG:
        index.add(doc_id, text)
    return index


def test_plural_query_matches_singular_documents():
    hits = gather_hits(build_index(), "Kettles!")
    assert [hit.doc_id for hit in hits] == ["kettle-stand", "copper-kettle", "enamel-kettle"]


def test_hits_carry_summed_bm25_scores_and_matched_terms():
    hits = gather_hits(build_index(), "copper kettles")
    top = hits[0]
    assert top.doc_id == "copper-kettle"
    # ln(3.2) for "copper" plus ln(16/7) for "kettle", both at average length
    assert top.score == pytest.approx(1.989829, abs=1e-6)
    assert top.terms == ("copper", "kettle")
    stand = hits[-1]
    assert stand.doc_id == "kettle-stand"
    # "kettle" twice in a document twice the average length
    assert stand.score == pytest.approx(0.893707, abs=1e-6)
    assert stand.terms == ("kettle",)


def test_weak_matches_below_the_relative_cutoff_are_dropped():
    hits = gather_hits(build_index(), "copper kettles")
    # enamel-kettle scores about 0.415 of the best hit and falls below the cutoff,
    # kettle-stand scores about 0.449 of it and survives
    assert [hit.doc_id for hit in hits] == ["copper-kettle", "copper-tray", "kettle-stand"]


def test_repeated_query_terms_count_once():
    hits = gather_hits(build_index(), "kettle Kettle kettles")
    assert [hit.doc_id for hit in hits] == ["kettle-stand", "copper-kettle", "enamel-kettle"]
    assert hits[0].score == pytest.approx(0.893707, abs=1e-6)
    assert all(hit.terms == ("kettle",) for hit in hits)


def test_ties_are_broken_by_doc_id_and_limit_truncates():
    hits = gather_hits(build_index(), "kettle", limit=2)
    assert [hit.doc_id for hit in hits] == ["kettle-stand", "copper-kettle"]


def test_queries_without_usable_or_known_terms_give_no_hits():
    index = build_index()
    assert gather_hits(index, "The and of, a") == []
    assert gather_hits(index, "silver spoons") == []


def test_limit_below_one_is_rejected():
    with pytest.raises(ValueError):
        gather_hits(build_index(), "kettle", limit=0)
