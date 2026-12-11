from brackish.treebank import parse_tree, surface_tokens

SPOKEN = (
    "( (S (NP-SBJ (PRP I)) (VP (VBP mean) (SBAR (-NONE- 0) (S (NP-SBJ (PRP we)) "
    "(VP (VBD left))))) (-DFL- E_S)) )"
)


def test_tokens_are_read_left_to_right_through_nested_subtrees():
    tree = parse_tree("( (S (NP (DT The) (NN cat)) (VP (VBD sat) (PP (IN on) (NP (DT the) (NN mat)))) (. .)) )")
    assert surface_tokens(tree) == ["The", "cat", "sat", "on", "the", "mat", "."]


def test_bracket_codes_and_quotes_become_plain_characters():
    tree = parse_tree("(S (`` ``) (NP (-LRB- -LRB-) (NN aside) (-RRB- -RRB-)) (VBD said) ('' ''))")
    assert surface_tokens(tree) == ['"', "(", "aside", ")", "said", '"']


def test_backslash_escapes_are_removed():
    tree = parse_tree("(NP (CD 1\\/2) (NN cup) (CC and\\/or) (SYM \\*\\*))")
    assert surface_tokens(tree) == ["1/2", "cup", "and/or", "**"]


def test_empty_elements_and_disfluency_markers_are_dropped():
    assert surface_tokens(parse_tree(SPOKEN)) == ["I", "mean", "we", "left"]


def test_keep_silent_keeps_marker_leaves_in_place():
    assert surface_tokens(parse_tree(SPOKEN), keep_silent=True) == ["I", "mean", "0", "we", "left", "E_S"]
    tree = parse_tree("(NP (QP (-LCB- -LCB-) (CD 5) (-RCB- -RCB-)) (-NONE- *U*))")
    assert surface_tokens(tree) == ["{", "5", "}"]
    assert surface_tokens(tree, keep_silent=True) == ["{", "5", "}", "*U*"]


def test_silent_tree_on_its_own():
    tree = parse_tree("(-NONE- *T*-1)")
    assert surface_tokens(tree) == []
    assert surface_tokens(tree, keep_silent=True) == ["*T*-1"]
