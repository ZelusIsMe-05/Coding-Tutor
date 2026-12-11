import pytest

from harmonica.morphotactics import Agglutinator, MorphotacticsError, Suffix


def test_suffix_vowels_follow_front_and_back_harmony():
    agg = Agglutinator()
    assert agg.surface("ev", "PL.LOC") == ("evlerde", ["ev", "ler", "de"])
    assert agg.surface("okul", "PL.ABL") == ("okullardan", ["okul", "lar", "dan"])


def test_high_vowel_suffixes_also_follow_rounding():
    agg = Agglutinator()
    assert agg.surface("göz", "ACC") == ("gözü", ["göz", "ü"])
    assert agg.surface("kuş", "ACC") == ("kuşu", ["kuş", "u"])
    assert agg.surface("gül", "P2SG") == ("gülün", ["gül", "ün"])


def test_vowel_final_stems_take_a_buffer_or_drop_the_suffix_vowel():
    agg = Agglutinator()
    assert agg.surface("araba", "DAT") == ("arabaya", ["araba", "ya"])
    assert agg.surface("kedi", "P1SG") == ("kedim", ["kedi", "m"])
    assert agg.surface("araba", "P1SG.LOC") == ("arabamda", ["araba", "m", "da"])


def test_each_suffix_harmonizes_with_the_word_built_so_far():
    agg = Agglutinator()
    assert agg.surface("kitap", "LOC") == ("kitapta", ["kitap", "ta"])
    assert agg.surface("kitap", "PL.LOC") == ("kitaplarda", ["kitap", "lar", "da"])
    assert agg.surface("kedi", " pl . acc ") == ("kedileri", ["kedi", "ler", "i"])


def test_out_of_order_or_repeated_position_class_is_a_morphotactic_error():
    agg = Agglutinator()
    with pytest.raises(MorphotacticsError):
        agg.surface("ev", "LOC.PL")
    with pytest.raises(MorphotacticsError):
        agg.surface("ev", "P1SG.P2SG")


def test_unknown_tag_raises_key_error():
    agg = Agglutinator()
    with pytest.raises(KeyError):
        agg.surface("ev", "PL.INS")


def test_custom_inventory_and_empty_gloss():
    agg = Agglutinator([Suffix("PL", 1, "lAr"), Suffix("COM", 2, "lA")])
    assert agg.surface("ev", "") == ("ev", ["ev"])
    assert agg.surface("okul", "pl.com") == ("okullarla", ["okul", "lar", "la"])
