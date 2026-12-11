import pytest

from scholia.corpus import AnnotatedCorpus

# Offsets: "Ada Lovelace" 0-12, "Charles Babbage" 17-32, "London" 36-42; length 43.
LOVELACE = "Ada Lovelace met Charles Babbage in London."
# Offsets: "Analytical Engine" 4-21, "1843" 39-43; length 44.
ENGINE = "The Analytical Engine was described in 1843."


def make_corpus():
    corpus = AnnotatedCorpus("babbage")
    corpus.add_document("d1", LOVELACE, [(0, 12, "PER")])
    corpus.add_document("d2", ENGINE)
    return corpus


def test_draft_is_a_copy_committed_in_offset_order():
    corpus = make_corpus()
    with corpus.amend("d1") as draft:
        assert draft == [(0, 12, "PER")]
        draft.append((36, 42, "LOC"))
        draft.append((17, 32, "PER"))
        assert corpus.spans("d1") == [(0, 12, "PER")]
    assert corpus.spans("d1") == [(0, 12, "PER"), (17, 32, "PER"), (36, 42, "LOC")]


def test_labels_are_normalized_with_the_corpus_rules():
    corpus = make_corpus()
    with corpus.amend("d2") as draft:
        draft.extend([(39, 43, " Date"), (4, 21, "i-work of art")])
    with corpus.amend("d1") as draft:
        draft.extend([(36, 42, "b-gpe"), (17, 32, "Person")])
    assert corpus.spans("d2") == [(4, 21, "WORK_OF_ART"), (39, 43, "DATE")]
    assert corpus.spans("d1") == [(0, 12, "PER"), (17, 32, "PER"), (36, 42, "LOC")]


def test_spans_equal_after_normalization_are_merged():
    corpus = make_corpus()
    with corpus.amend("d1") as draft:
        draft.append((0, 12, "person"))
        draft.append((0, 12, "B-PER"))
    assert corpus.spans("d1") == [(0, 12, "PER")]


def test_error_inside_the_block_discards_the_draft():
    corpus = make_corpus()
    with pytest.raises(RuntimeError):
        with corpus.amend("d1") as draft:
            draft.clear()
            draft.append((17, 32, "PER"))
            raise RuntimeError("annotator cancelled")
    assert corpus.spans("d1") == [(0, 12, "PER")]


@pytest.mark.parametrize("span", [(36, 44, "LOC"), (12, 12, "PER"), (-1, 3, "PER"), (36, 42, " b- ")])
def test_invalid_span_raises_value_error_and_keeps_old_spans(span):
    corpus = make_corpus()
    with pytest.raises(ValueError):
        with corpus.amend("d1") as draft:
            draft.append((17, 32, "PER"))
            draft.append(span)
    assert corpus.spans("d1") == [(0, 12, "PER")]


def test_clearing_the_draft_removes_every_span():
    corpus = make_corpus()
    with corpus.amend("d1") as draft:
        draft.clear()
    assert corpus.spans("d1") == []


def test_unknown_document_raises_key_error():
    corpus = make_corpus()
    with pytest.raises(KeyError):
        with corpus.amend("d9"):
            pass
