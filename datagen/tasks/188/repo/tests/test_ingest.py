import pytest

from dragnet.errors import DuplicateDocument
from dragnet.store import PositionalIndex, ingest, vocabulary


def test_ingest_records_positions_and_counts_indexed_terms():
    index = PositionalIndex()
    count = ingest(index, "d1", "The Red Fox jumped over the red fence.")
    assert count == 6
    assert len(index) == 1
    assert index.positions("red", "d1") == [1, 6]
    assert index.positions("fence", "d1") == [7]
    assert index.positions("the", "d1") == []


def test_skipped_words_keep_their_positions_for_phrases():
    index = PositionalIndex()
    ingest(index, "d1", "Fox in the den")
    ingest(index, "d2", "fox den")
    assert index.phrase_search("fox in the den") == ["d1"]
    assert index.phrase_search("Fox on the den") == ["d1"]
    assert index.phrase_search("fox den") == ["d2"]


def test_document_frequency_counts_documents_not_occurrences():
    index = PositionalIndex()
    ingest(index, "d1", "red red red")
    ingest(index, "d2", "Red fox")
    assert index.document_frequency("red") == 2
    assert index.document_frequency("fox") == 1
    assert index.positions("red", "d1") == [0, 1, 2]


def test_new_documents_appear_in_phrase_results_answered_before():
    index = PositionalIndex()
    ingest(index, "d1", "red fox")
    assert index.phrase_search("red fox") == ["d1"]
    ingest(index, "d2", "a red fox")
    assert index.phrase_search("red fox") == ["d1", "d2"]


def test_duplicate_id_is_rejected_and_index_left_unchanged():
    index = PositionalIndex()
    ingest(index, "d1", "red fox")
    with pytest.raises(DuplicateDocument):
        ingest(index, "d1", "blue fox")
    assert len(index) == 1
    assert index.document_frequency("blue") == 0
    assert index.positions("fox", "d1") == [1]
    assert index.phrase_search("blue fox") == []


def test_document_without_indexable_words_is_still_registered():
    index = PositionalIndex()
    assert ingest(index, "d3", "Of the AND") == 0
    assert len(index) == 1
    assert vocabulary(index) == []
    with pytest.raises(DuplicateDocument):
        ingest(index, "d3", "fresh words")
