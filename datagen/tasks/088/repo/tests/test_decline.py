from declina.tables import Cell, decline


def forms(headword, number=None):
    return [cell.form for cell in decline(headword, number)]


def gen_plural(headword):
    return [cell.form for cell in decline(headword, "pl") if cell.case == "gen"][0]


def test_first_declension_table_follows_the_project_case_order():
    assert list(decline("puella, -ae f 1")) == [
        ("nom", "sg", "puella"), ("voc", "sg", "puella"), ("acc", "sg", "puellam"),
        ("gen", "sg", "puellae"), ("dat", "sg", "puellae"), ("abl", "sg", "puella"),
        ("nom", "pl", "puellae"), ("voc", "pl", "puellae"), ("acc", "pl", "puellas"),
        ("gen", "pl", "puellarum"), ("dat", "pl", "puellis"), ("abl", "pl", "puellis"),
    ]


def test_oblique_cells_are_built_on_the_genitive_stem():
    assert forms("rex, regis m 3") == [
        "rex", "rex", "regem", "regis", "regi", "rege",
        "reges", "reges", "reges", "regum", "regibus", "regibus",
    ]


def test_number_filter_keeps_table_order_and_expands_abbreviated_genitive():
    assert forms("dominus, -i m 2", "sg") == [
        "dominus", "domine", "dominum", "domini", "domino", "domino",
    ]
    assert list(decline("dominus, -i m 2", number="pl")) == [
        Cell("nom", "pl", "domini"), Cell("voc", "pl", "domini"), Cell("acc", "pl", "dominos"),
        Cell("gen", "pl", "dominorum"), Cell("dat", "pl", "dominis"), Cell("abl", "pl", "dominis"),
    ]


def test_neuter_nouns_share_nominative_vocative_and_accusative():
    assert forms("corpus, corporis n 3") == [
        "corpus", "corpus", "corpus", "corporis", "corpori", "corpore",
        "corpora", "corpora", "corpora", "corporum", "corporibus", "corporibus",
    ]
    assert forms("bellum, -i n 2") == [
        "bellum", "bellum", "bellum", "belli", "bello", "bello",
        "bella", "bella", "bella", "bellorum", "bellis", "bellis",
    ]


def test_i_stems_insert_i_before_the_genitive_plural_ending():
    assert gen_plural("urbs, urbis f 3") == "urbium"
    assert gen_plural("nox, noctis f 3") == "noctium"
    assert gen_plural("civis, civis m 3") == "civium"
    assert gen_plural("consul, consulis m 3") == "consulum"


def test_cells_are_generated_lazily_with_named_fields():
    cells = decline("nox, noctis f 3")
    first = next(cells)
    assert (first.case, first.number, first.form) == ("nom", "sg", "nox")
    second = next(cells)
    assert (second.case, second.number, second.form) == ("voc", "sg", "nox")
    assert next(cells).form == "noctem"
