import pytest

from spanlore.inventory import entity_inventory
from spanlore.schemes import UnknownSchemeError


def tagged(text, tags):
    return list(zip(text.split(), tags.split()))


BIO_CORPUS = [
    tagged("Ada Lovelace met Charles Babbage in London", "B-PER I-PER O B-PER I-PER O B-LOC"),
    tagged("ada lovelace wrote notes", "B-PER I-PER O O"),
    tagged("The Royal Society is in London", "O B-ORG I-ORG O O B-LOC"),
]


def test_counts_mentions_per_type_with_top_mention_text():
    rows = entity_inventory(BIO_CORPUS)
    assert rows == [
        ("PER", 3, "ada lovelace"),
        ("LOC", 2, "london"),
        ("ORG", 1, "royal society"),
    ]


def test_scheme_name_is_resolved_through_aliases_and_case():
    sentence = tagged("Marie Curie lived in Paris", "B-PER E-PER O O S-LOC")
    assert entity_inventory([sentence], scheme=" IOBES") == [
        ("LOC", 1, "paris"),
        ("PER", 1, "marie curie"),
    ]


def test_bilou_unit_and_last_tags_close_spans():
    sentence = tagged("Paris Berlin and New York", "U-LOC U-LOC O B-LOC L-LOC")
    rows = entity_inventory([sentence], scheme="BILOU")
    assert rows == [("LOC", 3, "berlin")]


def test_legacy_entity_codes_are_merged_into_canonical_types():
    corpus = [
        tagged("Grace Hopper joined IBM", "B-PERSON I-PERSON O B-ORGANIZATION"),
        tagged("Alan Turing visited Manchester", "B-PER I-PER O B-GPE"),
    ]
    assert entity_inventory(corpus) == [
        ("PER", 2, "alan turing"),
        ("LOC", 1, "manchester"),
        ("ORG", 1, "ibm"),
    ]


def test_mention_texts_are_normalized_like_the_rest_of_the_project():
    corpus = [
        tagged("Jean - Paul Sartre wrote", "B-PER I-PER I-PER I-PER O"),
        tagged("JEAN-PAUL SARTRE spoke", "B-PER I-PER O"),
    ]
    rows = entity_inventory(corpus)
    assert len(rows) == 1
    assert rows[0].label == "PER"
    assert rows[0].mentions == 2
    assert rows[0].top_surface == "jean-paul sartre"


def test_min_count_drops_rare_types():
    rows = entity_inventory(BIO_CORPUS, min_count=2)
    assert [(row.label, row.mentions) for row in rows] == [("PER", 3), ("LOC", 2)]


def test_unknown_scheme_raises_the_scheme_lookup_error():
    with pytest.raises(UnknownSchemeError):
        entity_inventory(BIO_CORPUS, scheme="bmewo")
