import re

import pytest

from exemplar.tagged import TaggedReader, collect_examples

CORPUS = """\
# sample: news, file 1
The/at old/jj man/nn sat/vbd ./.
Dogs/nns bark/vb ./.

A/at red/jj car/nn and/cc a/at blue/jj truck/nn passed/vbd ./.
It/pps rained/vbd ./.
# file 2
Big/jj dogs/nns ran/vbd ./.
"""

ADJ_NOUN = r"/JJ \S+/NN"


def test_collects_sentences_whose_tagged_text_matches():
    reader = TaggedReader(CORPUS)
    assert collect_examples(reader, ADJ_NOUN) == [
        "The old man sat .",
        "A red car and a blue truck passed .",
        "Big dogs ran .",
    ]


def test_reading_stops_after_the_sentence_that_completes_the_collection():
    reader = TaggedReader(CORPUS)
    assert collect_examples(reader, ADJ_NOUN, limit=1) == ["The old man sat ."]
    assert reader.position == 2
    assert reader.sentences_read == 1
    assert collect_examples(reader, ADJ_NOUN, limit=1) == ["A red car and a blue truck passed ."]
    assert reader.position == 5
    assert reader.sentences_read == 3


def test_tags_are_matched_as_the_reader_reports_them():
    mapped = TaggedReader(CORPUS, tag_map={"jj": "ADJ", "nn": "NOUN", "nns": "NOUN"})
    assert collect_examples(mapped, r"/ADJ \S+/NOUN\b") == [
        "The old man sat .",
        "A red car and a blue truck passed .",
        "Big dogs ran .",
    ]
    plain = TaggedReader(CORPUS)
    assert collect_examples(plain, r"/jj ") == []
    assert plain.exhausted


def test_running_out_of_corpus_returns_what_was_found():
    reader = TaggedReader(CORPUS)
    assert collect_examples(reader, r"/VBD\b", limit=10) == [
        "The old man sat .",
        "A red car and a blue truck passed .",
        "It rained .",
        "Big dogs ran .",
    ]
    assert reader.sentences_read == 5
    assert collect_examples(reader, r"/VBD\b") == []


def test_compiled_pattern_keeps_its_flags():
    reader = TaggedReader(CORPUS)
    assert collect_examples(reader, re.compile(r"^dogs/", re.IGNORECASE), limit=3) == ["Dogs bark ."]


def test_non_positive_limit_is_rejected_before_reading():
    reader = TaggedReader(CORPUS)
    with pytest.raises(ValueError):
        collect_examples(reader, ADJ_NOUN, limit=0)
    assert reader.position == 0
    assert reader.sentences_read == 0
