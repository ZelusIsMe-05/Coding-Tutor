from trellis.corpus import parse_tagged_line
from trellis.transitions import transition_table

SENTENCES = [
    parse_tagged_line("the/DET dog/NOUN barks/VERB"),
    parse_tagged_line("dogs/NOUN bark/VERB"),
    parse_tagged_line("a/DET cat/NOUN"),
]


def test_table_holds_smoothed_transition_probabilities():
    assert transition_table(SENTENCES) == (
        "\tDET\tNOUN\tVERB\n"
        "<s>\t0.633\t0.333\t0.033\n"
        "DET\t0.033\t0.933\t0.033\n"
        "NOUN\t0.033\t0.033\t0.933\n"
        "VERB\t0.333\t0.333\t0.333"
    )


def test_digits_controls_decimal_places():
    lines = transition_table(SENTENCES, digits=2).split("\n")
    assert lines[1] == "<s>\t0.63\t0.33\t0.03"
    assert lines[2] == "DET\t0.03\t0.93\t0.03"


def test_columns_are_sorted_alphabetically():
    table = transition_table([parse_tagged_line("time/NOUN flies/VERB fast/ADV")], digits=4)
    assert table.split("\n") == [
        "\tADV\tNOUN\tVERB",
        "<s>\t0.0333\t0.9333\t0.0333",
        "ADV\t0.3333\t0.3333\t0.3333",
        "NOUN\t0.0333\t0.0333\t0.9333",
        "VERB\t0.9333\t0.0333\t0.0333",
    ]


def test_row_without_outgoing_transitions_is_uniform():
    table = transition_table([parse_tagged_line("stop/VERB"), parse_tagged_line("go/VERB now/ADV")])
    assert table.split("\n") == [
        "\tADV\tVERB",
        "<s>\t0.050\t0.950",
        "ADV\t0.500\t0.500",
        "VERB\t0.950\t0.050",
    ]


def test_no_tokens_gives_empty_string():
    assert transition_table([]) == ""
    assert transition_table([[], []]) == ""
