from akin.report import AlignmentRows, render_alignment


def test_substitutions_and_a_trailing_insertion():
    rows = render_alignment("kitten", "sitting")
    assert rows == AlignmentRows(top="kitten-", gutter=".|||.| ", bottom="sitting", edits=3)


def test_letters_differing_only_in_case_are_matches():
    rows = render_alignment("Paris", "paris")
    assert rows == AlignmentRows(top="Paris", gutter="|||||", bottom="paris", edits=0)


def test_deleted_character_leaves_a_gap_in_the_bottom_row():
    rows = render_alignment("colour", "color")
    assert rows.edits == 1
    assert str(rows) == "colour\n|||| |\ncolo-r"


def test_insertion_next_to_a_case_only_difference():
    rows = render_alignment("McDonald", "Macdonald")
    assert rows == AlignmentRows(top="M-cDonald", gutter="| |||||||", bottom="Macdonald", edits=1)


def test_empty_source_is_all_insertions():
    rows = render_alignment("", "abc")
    assert rows == AlignmentRows(top="---", gutter="   ", bottom="abc", edits=3)


def test_two_empty_strings_give_empty_rows():
    assert render_alignment("", "") == AlignmentRows(top="", gutter="", bottom="", edits=0)
