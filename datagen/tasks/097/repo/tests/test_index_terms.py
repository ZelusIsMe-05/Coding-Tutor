from kerf.terms import index_terms


def test_words_are_lowercased_and_punctuation_is_dropped():
    assert index_terms("Hello, World! It's 2024 -- fine?") == ["hello", "world", "it's", "2024", "fine"]


def test_links_become_host_terms_and_are_never_cut():
    text = (
        "Read https://WWW.Example.org/docs?id=3. Or http://news.site.io#top! "
        "(see https://docs.longhostname-example.com)"
    )
    assert index_terms(text) == [
        "read",
        "url:example.org",
        "or",
        "url:news.site.io",
        "see",
        "url:docs.longhostname-example.com",
    ]


def test_word_of_maximum_length_stays_whole_but_one_more_letter_is_cut():
    assert index_terms("Abbreviation abbreviations") == ["abbreviation", "abbreviation", "s"]


def test_long_words_are_cut_into_fixed_size_pieces():
    assert index_terms("antidisestablishmentarianism and counterrevolutionary's") == [
        "antidisestab",
        "lishmentaria",
        "nism",
        "and",
        "counterrevol",
        "utionary's",
    ]


def test_keep_case_preserves_words_but_not_link_hosts():
    text = "McDonald's opens https://Shop.Example.com/menu Internationalization"
    assert index_terms(text, keep_case=True) == [
        "McDonald's",
        "opens",
        "url:shop.example.com",
        "Internationa",
        "lization",
    ]


def test_text_without_words_or_links_gives_no_terms():
    assert index_terms("... -- !!! \U0001F642") == []
    assert index_terms("") == []
