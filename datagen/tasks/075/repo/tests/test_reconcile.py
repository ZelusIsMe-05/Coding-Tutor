import pytest

from kindred.errors import ParameterError
from kindred.matching import AmbiguousMatch, reconcile

PIONEERS = ["Ada Lovelace", "Alan Turing", "Grace Hopper"]


def test_names_resolve_to_closest_entry_ignoring_case_order_and_punctuation():
    result = reconcile(["lovelace, ADA", "Grace Hoper", "Turing"], PIONEERS)
    assert result == {
        "lovelace, ADA": "Ada Lovelace",
        "Grace Hoper": "Grace Hopper",
        "Turing": None,
    }


def test_score_equal_to_cutoff_is_accepted():
    # 12 shared padded bigrams out of 12 + 13: 24 / 25 = 0.96
    assert reconcile(["Grace Hoper"], PIONEERS, cutoff=0.96) == {"Grace Hoper": "Grace Hopper"}


def test_single_letter_slip_on_short_name_falls_below_cutoff():
    # "ash jon" vs "ash john": 7 shared bigrams out of 8 + 9 -> 14 / 17, about 0.82
    canonical = ["John Ash", "Grace Hopper"]
    assert reconcile(["Jon Ash"], canonical, cutoff=0.85) == {"Jon Ash": None}
    assert reconcile(["Jon Ash"], canonical, cutoff=0.8) == {"Jon Ash": "John Ash"}


def test_tied_entries_raise_ambiguity_error_with_candidates():
    canonical = ["Lee, Ann", "Grace Hopper", "Ann Lee"]
    with pytest.raises(AmbiguousMatch) as info:
        reconcile(["Grace Hopper", "ANN LEE"], canonical)
    assert info.value.name == "ANN LEE"
    assert info.value.candidates == ("Lee, Ann", "Ann Lee")
    assert info.value.code == "E_AMBIGUOUS"


def test_repeated_canonical_entries_count_once():
    canonical = ["Grace Hopper", "Ada Lovelace", "Grace Hopper"]
    assert reconcile(["grace hopper"], canonical) == {"grace hopper": "Grace Hopper"}


def test_out_of_range_cutoff_raises_parameter_error_with_range_code():
    with pytest.raises(ParameterError) as info:
        reconcile(["Ann Lee"], ["Ann Lee"], cutoff=1.5)
    assert info.value.code == "E_RANGE"
    assert str(info.value).startswith("[E_RANGE] cutoff")
    with pytest.raises(ParameterError) as info:
        reconcile(["Ann Lee"], ["Ann Lee"], cutoff=0)
    assert info.value.code == "E_RANGE"


def test_non_numeric_cutoff_raises_parameter_error_with_type_code():
    with pytest.raises(ParameterError) as info:
        reconcile([], PIONEERS, cutoff="0.8")
    assert info.value.code == "E_TYPE"
    with pytest.raises(ParameterError) as info:
        reconcile([], PIONEERS, cutoff=True)
    assert info.value.code == "E_TYPE"


def test_no_canonical_entries_maps_every_name_to_none():
    assert reconcile(["Ann Lee", "Bo"], []) == {"Ann Lee": None, "Bo": None}
