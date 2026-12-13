import pytest

from flexure.lexicon import FormLexicon
from flexure.weights import UnknownFeature

ROSA = {
    "N.SG.NOM": "rosa",
    "N.SG.GEN": "rosae",
    "N.SG.DAT": "rosae",
    "N.SG.ACC": "rosam",
    "N.SG.ABL": "rosa",
    "N.PL.NOM": "rosae",
    "N.PL.GEN": "rosarum",
    "N.PL.DAT": "rosis",
    "N.PL.ACC": "rosas",
    "N.PL.ABL": "rosis",
}


def test_cells_are_weighted_by_their_features():
    lexicon = FormLexicon()
    assert lexicon.add_paradigm("rosa", ROSA) == 10
    assert lexicon.analyses("rosam") == [("rosa", "N.SG.ACC", 0.8)]
    assert lexicon.analyses("rosarum") == [("rosa", "N.PL.GEN", 0.3)]
    assert lexicon.analyses("rosas") == [("rosa", "N.PL.ACC", 0.48)]


def test_syncretic_cells_share_the_weight():
    lexicon = FormLexicon()
    lexicon.add_paradigm("rosa", ROSA)
    assert lexicon.analyses("rosae") == [
        ("rosa", "N.PL.NOM", 0.2),
        ("rosa", "N.SG.GEN", 0.1667),
        ("rosa", "N.SG.DAT", 0.1333),
    ]
    assert lexicon.analyses("rosa") == [("rosa", "N.SG.NOM", 0.5), ("rosa", "N.SG.ABL", 0.15)]
    assert lexicon.analyses("rosis") == [("rosa", "N.PL.DAT", 0.12), ("rosa", "N.PL.ABL", 0.09)]


def test_gaps_of_a_defective_paradigm_are_skipped():
    lexicon = FormLexicon()
    stored = lexicon.add_paradigm(
        "vis", {"N.SG.NOM": "vis", "N.SG.GEN": "-", "N.SG.DAT": "", "N.SG.ACC": "vim", "N.SG.ABL": "vi"}
    )
    assert stored == 3
    assert len(lexicon) == 3
    assert "-" not in lexicon
    assert lexicon.analyses("vi") == [("vis", "N.SG.ABL", 0.3)]


def test_existing_reading_gets_the_new_weight_and_other_lemmas_stay():
    lexicon = FormLexicon()
    lexicon.add_form("res", "res", "N.SG.NOM", weight=5.0)
    lexicon.add_form("rei", "reus", "N.SG.GEN", weight=0.25)
    stored = lexicon.add_paradigm(
        "res", {"N.SG.NOM": "res", "N.PL.NOM": "res", "N.PL.ACC": "res", "N.SG.GEN": "rei"}
    )
    assert stored == 4
    assert lexicon.analyses("res") == [
        ("res", "N.SG.NOM", 0.3333),
        ("res", "N.PL.NOM", 0.2),
        ("res", "N.PL.ACC", 0.16),
    ]
    assert lexicon.analyses("rei") == [("res", "N.SG.GEN", 0.5), ("reus", "N.SG.GEN", 0.25)]


def test_unknown_feature_leaves_the_lexicon_unchanged():
    lexicon = FormLexicon()
    lexicon.add_paradigm("rosa", ROSA)
    before = lexicon.to_records()
    with pytest.raises(UnknownFeature):
        lexicon.add_paradigm(
            "lupus", {"N.SG.NOM": "lupus", "N.PL.NOM": "rosae", "N.SG.ERG": "lupo"}
        )
    assert lexicon.to_records() == before
    assert "lupus" not in lexicon


def test_blank_lemma_is_rejected():
    lexicon = FormLexicon()
    with pytest.raises(ValueError):
        lexicon.add_paradigm("  ", {"N.SG.NOM": "x"})
