from pareword.stemmer import RuleStemmer, SuffixRule


def test_irregular_forms_bypass_the_rules():
    stemmer = RuleStemmer()
    assert stemmer.base_form("Went") == "go"
    assert stemmer.base_form("mice") == "mouse"
    custom = RuleStemmer(extra_irregular={"Oxen": "OX"})
    assert custom.base_form("oxen") == "ox"


def test_too_short_stem_falls_back_to_a_shorter_suffix():
    stemmer = RuleStemmer()
    assert stemmer.base_form("dies") == "die"
    assert stemmer.base_form("flies") == "fly"
    assert stemmer.base_form("tried") == "try"


def test_word_is_kept_when_every_stem_is_too_short():
    stemmer = RuleStemmer()
    assert stemmer.base_form("sing") == "sing"
    assert stemmer.base_form("being") == "being"
    assert stemmer.base_form("Bring") == "bring"
    assert stemmer.base_form("seeing") == "see"


def test_doubled_consonants_are_undoubled_only_where_allowed():
    stemmer = RuleStemmer()
    assert stemmer.base_form("hopping") == "hop"
    assert stemmer.base_form("stuffed") == "stuff"
    assert stemmer.base_form("adding") == "add"
    assert stemmer.base_form("falling") == "fall"


def test_silent_e_returns_on_one_syllable_cvc_stems():
    stemmer = RuleStemmer()
    assert stemmer.base_form("hoping") == "hope"
    assert stemmer.base_form("typed") == "type"
    assert stemmer.base_form("visited") == "visit"
    assert stemmer.base_form("snowed") == "snow"
    assert stemmer.base_form("fixed") == "fix"


def test_plural_rules_never_restore_e():
    stemmer = RuleStemmer()
    assert stemmer.base_form("hops") == "hop"
    assert stemmer.base_form("boxes") == "box"
    assert stemmer.base_form("wishes") == "wish"


def test_custom_rules_replace_the_defaults():
    stemmer = RuleStemmer(rules=[SuffixRule("ness", "", False), SuffixRule("iness", "y", False)])
    assert stemmer.base_form("happiness") == "happy"
    assert stemmer.base_form("kindness") == "kind"
    assert stemmer.base_form("dogs") == "dogs"
