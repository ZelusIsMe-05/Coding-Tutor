import pytest

from paradigma.errors import TableFormatError
from paradigma.table import Paradigm

WALK = [
    "# English verb: walk",
    "walk\twalks\tV;PRES;3;SING",
    "walk\twalked\tV;PST",
    "",
    "walk\twill walk\tV;FUT",
]


def test_rows_are_keyed_by_canonical_bundles():
    table = Paradigm.from_rows(WALK)
    assert table.lemma == "walk"
    assert table.bundles() == ["3;PRS;SG;V", "FUT;V", "PST;V"]
    assert table.form("v+3+sg+prs") == "walks"
    assert table.form("FUT;V") == "will walk"


def test_cells_may_be_aligned_with_spaces():
    rows = [
        "go    went     V;PST",
        "go    gone     V;PTCP;PST",
        "go\tgoing\tV;V.PTCP;PRES",
    ]
    table = Paradigm.from_rows(rows)
    assert len(table) == 3
    assert table.form("PST;V") == "went"
    assert table.form("PST;V.PTCP;V") == "gone"
    assert table.form("PRS;V;V.PTCP") == "going"


def test_bundles_spelled_differently_are_duplicates():
    rows = [
        "walk\twalks\tV;PRS;3;SG",
        "# the same cell again, in the old spelling",
        "walk\twalkes\t3;SING;PRES;V",
    ]
    with pytest.raises(TableFormatError) as info:
        Paradigm.from_rows(rows)
    assert info.value.lineno == 3


def test_wrong_cell_count_reports_physical_line_number():
    rows = ["# header", "", "run\tran\tV;PST", "run\truns"]
    with pytest.raises(TableFormatError) as info:
        Paradigm.from_rows(rows)
    assert info.value.lineno == 4


def test_rows_must_share_one_lemma():
    rows = ["run\tran\tV;PST", "walk\twalked\tV;PST"]
    with pytest.raises(TableFormatError) as info:
        Paradigm.from_rows(rows)
    assert info.value.lineno == 2


def test_table_without_data_lines_is_rejected():
    with pytest.raises(TableFormatError) as info:
        Paradigm.from_rows(["# only a comment", "   ", ""])
    assert info.value.lineno == 0
