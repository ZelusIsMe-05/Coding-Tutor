import pytest

from punctum.document import Document
from punctum.errors import AtomicSplitError

# Tokens: We(0,2) wo(3,5) n’t(5,8) visit(9,14) the(15,18) Straße(19,25) again(26,31) .(31,32)
PROSE = "We won’t visit the Straße again."
# Tokens: Docs(0,4) at(5,7) https://Example.org/API(8,31) and(32,35) more(36,40) .(40,41)
LINKED = "Docs at https://Example.org/API and more."


def test_fully_covered_tokens_come_back_in_canonical_form():
    doc = Document(PROSE)
    assert doc.excerpt(0, len(PROSE)) == ["we", "wo", "n't", "visit", "the", "strasse", "again", "."]


def test_partly_covered_ordinary_tokens_are_left_out():
    doc = Document(PROSE)
    # 4 falls inside "wo" and 24 inside "Straße": both are dropped, nothing is raised.
    assert doc.excerpt(4, 24) == ["n't", "visit", "the"]
    assert doc.excerpt(10, 12) == []


def test_end_past_the_text_is_clamped():
    doc = Document(PROSE)
    assert doc.excerpt(26, 100) == ["again", "."]


def test_cutting_a_url_raises_atomic_split_error():
    doc = Document(LINKED)
    with pytest.raises(AtomicSplitError) as right_cut:
        doc.excerpt(0, 20)
    assert right_cut.value.token == "https://Example.org/API"
    assert right_cut.value.offset == 20
    with pytest.raises(AtomicSplitError) as left_cut:
        doc.excerpt(12, 41)
    assert left_cut.value.offset == 12


def test_cutting_a_handle_is_refused_too():
    doc = Document("ping @dev_team now")
    with pytest.raises(AtomicSplitError) as cut:
        doc.excerpt(0, 9)
    assert cut.value.token == "@dev_team"
    assert doc.excerpt(2, 18) == ["@dev_team", "now"]


def test_boundaries_on_atomic_token_edges_cut_nothing():
    doc = Document(LINKED)
    assert doc.excerpt(5, 31) == ["at", "https://example.org/api"]
    assert doc.excerpt(31, 41) == ["and", "more", "."]


def test_invalid_span_raises_value_error():
    doc = Document(PROSE)
    with pytest.raises(ValueError):
        doc.excerpt(10, 3)
    with pytest.raises(ValueError):
        doc.excerpt(-1, 4)
