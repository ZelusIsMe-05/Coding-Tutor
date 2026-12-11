import pytest

from keyslip.errors import UnexplainedTypo
from keyslip.slips import Slip, diagnose_slip


def test_identical_words_have_no_slip():
    assert diagnose_slip("cat", "cat") is None


def test_missing_letter_is_reported_as_omitted():
    assert diagnose_slip("receive", "receve") is Slip.OMITTED
    assert diagnose_slip("cat", "at") is Slip.OMITTED


def test_stray_letter_is_reported_as_inserted():
    assert diagnose_slip("cat", "cart") is Slip.INSERTED
    assert diagnose_slip("cat", "cats") is Slip.INSERTED


def test_stray_copy_of_previous_letter_is_reported_as_doubled():
    assert diagnose_slip("letter", "lettter") is Slip.DOUBLED
    assert diagnose_slip("banana", "bannana") is Slip.DOUBLED
    assert diagnose_slip("ab", "aab") is Slip.DOUBLED


def test_reversed_neighbours_are_reported_as_swapped():
    assert diagnose_slip("form", "from") is Slip.SWAPPED
    assert diagnose_slip("receive", "recieve") is Slip.SWAPPED


def test_one_wrong_letter_is_reported_as_struck():
    assert diagnose_slip("cat", "cut") is Slip.STRUCK
    assert diagnose_slip("Cat", "cat") is Slip.STRUCK


@pytest.mark.parametrize(
    "intended, typed",
    [
        ("cat", "dog"),    # three wrong letters
        ("cat", "cog"),    # two adjacent wrong letters that are not a swap
        ("abcd", "adcb"),  # letters exchanged across a gap
        ("cat", "c"),      # two letters missing
        ("cat", "dots"),   # one letter longer but not a single insertion
    ],
)
def test_more_than_one_slip_raises_unexplained_typo(intended, typed):
    with pytest.raises(UnexplainedTypo):
        diagnose_slip(intended, typed)
