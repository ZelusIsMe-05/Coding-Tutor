from wringer.scrub import Scrubber


def test_addresses_are_masked_in_order_without_trailing_punctuation():
    scrubber = Scrubber()
    masked, mapping = scrubber.mask_urls("Read https://docs.example.org/guide, then www.wiki.xyz today.")
    assert masked == "Read <url_1>, then <url_2> today."
    assert mapping == {"<url_1>": "https://docs.example.org/guide", "<url_2>": "www.wiki.xyz"}


def test_bare_domain_needs_a_path_to_reach_the_default_minimum():
    scrubber = Scrubber()
    masked, mapping = scrubber.mask_urls("Shop at amazon.com or amazon.com/deals.")
    assert masked == "Shop at amazon.com or <url_1>."
    assert mapping == {"<url_1>": "amazon.com/deals"}


def test_file_names_numbers_and_abbreviations_are_left_alone():
    scrubber = Scrubber()
    text = "Open notes.txt, version 3.14, e.g. now"
    assert scrubber.mask_urls(text) == (text, {})


def test_repeated_address_reuses_its_placeholder():
    scrubber = Scrubber()
    masked, mapping = scrubber.mask_urls("www.a-b.com and www.c.io then www.a-b.com")
    assert masked == "<url_1> and <url_2> then <url_1>"
    assert list(mapping.items()) == [("<url_1>", "www.a-b.com"), ("<url_2>", "www.c.io")]


def test_minimum_score_and_template_come_from_the_scrubber():
    scrubber = Scrubber(min_url_score=1.5, url_placeholder="[LINK$n]")
    masked, mapping = scrubber.mask_urls("See python.org and 10.0.0.1 now")
    assert masked == "See [LINK1] and 10.0.0.1 now"
    assert mapping == {"[LINK1]": "python.org"}


def test_numeric_host_with_scheme_port_and_path_is_masked():
    scrubber = Scrubber()
    masked, mapping = scrubber.mask_urls("GET http://10.0.0.1:8080/admin failed")
    assert masked == "GET <url_1> failed"
    assert mapping == {"<url_1>": "http://10.0.0.1:8080/admin"}


def test_empty_text_gives_empty_mapping():
    assert Scrubber().mask_urls("") == ("", {})
