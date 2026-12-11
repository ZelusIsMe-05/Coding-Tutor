import pytest

from glossbook.corpus import GlossedCorpus, TextSource, read_example
from glossbook.validation import GlossError

LEZGIAN = """
# lez-1
Gila abur-u-n ferma hamišaluǧ güǧüna amuq'-da-č
now they-OBL-GEN farm forever behind stay-FUT-NEG
'Now their farm will not stay behind forever.'
"""

GREENLANDIC = """
   palasi=lu niuirtur=lu
priest=and shopkeeper=and

‘both the priest and the shopkeeper’
"""

TURKISH = "ev-ler-de otur-uyor-uz\nhouse-PL-LOC sit-PROG-1PL\n'We are sitting in the houses.'"


def test_reads_id_aligned_morphs_and_translation():
    assert read_example(LEZGIAN) == {
        "id": "lez-1",
        "words": [
            [("Gila", "now")],
            [("abur", "they"), ("u", "OBL"), ("n", "GEN")],
            [("ferma", "farm")],
            [("hamišaluǧ", "forever")],
            [("güǧüna", "behind")],
            [("amuq'", "stay"), ("da", "FUT"), ("č", "NEG")],
        ],
        "translation": "Now their farm will not stay behind forever.",
    }


def test_clitic_boundaries_blank_lines_and_curly_quotes():
    assert read_example(GREENLANDIC) == {
        "id": None,
        "words": [[("palasi", "priest"), ("lu", "and")], [("niuirtur", "shopkeeper"), ("lu", "and")]],
        "translation": "both the priest and the shopkeeper",
    }


def test_word_count_mismatch_is_reported_for_the_whole_line():
    block = "ev-ler-de otur-uyor-uz\nhouse-PL-LOC\n'We are sitting in the houses.'"
    with pytest.raises(GlossError) as excinfo:
        read_example(block)
    assert (excinfo.value.code, excinfo.value.word) == ("IGT-WORDS", 0)


def test_morpheme_boundary_mismatch_points_at_the_word():
    block = "ev-ler-de otur-uyor-uz\nhouse-PL-LOC sit-PROG.1PL\n'We are sitting in the houses.'"
    with pytest.raises(GlossError) as excinfo:
        read_example(block)
    assert (excinfo.value.code, excinfo.value.word) == ("IGT-HYPHEN", 2)


def test_clitic_boundary_mismatch_has_its_own_code():
    block = "palasi=lu niuirtur=lu\npriest=and shopkeeper.and\n'both the priest and the shopkeeper'"
    with pytest.raises(GlossError) as excinfo:
        read_example(block)
    assert (excinfo.value.code, excinfo.value.word) == ("IGT-CLITIC", 2)


def test_person_prefixed_labels_pass_but_unknown_abbreviations_fail():
    assert read_example(TURKISH)["words"][1] == [("otur", "sit"), ("uyor", "PROG"), ("uz", "1PL")]
    block = "# lat-3\ninsul-arum\nisland-GEN.PLUR\n'of the islands'"
    with pytest.raises(GlossError) as excinfo:
        read_example(block)
    assert (excinfo.value.code, excinfo.value.word) == ("IGT-ABBR", 1)


def test_wrong_number_of_lines_is_a_plain_value_error():
    with pytest.raises(ValueError) as excinfo:
        read_example("# tr-2\nev-ler-de\nhouse-PL-LOC\n")
    assert not isinstance(excinfo.value, GlossError)


def test_corpus_reads_every_block_of_a_text_source():
    corpus = GlossedCorpus(TextSource(LEZGIAN + "\n" + TURKISH + "\n\n\n# lat-4\ninsul-arum\nisland-GEN.PL\n'of the islands'"))
    assert [example["id"] for example in corpus.examples] == ["lez-1", None, "lat-4"]
    assert corpus.gram_tags()["PL"] == 3
