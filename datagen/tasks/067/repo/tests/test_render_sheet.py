from quillet.tokenizer import render_sheet


def test_header_names_document_and_counts_tokens():
    sheet = render_sheet("Hello world.", "a1")
    assert sheet.splitlines()[0] == "# sheet a1 (3 tokens)"


def test_rows_give_position_span_kind_and_form():
    sheet = render_sheet("Hello world.", "a1")
    assert sheet.splitlines()[1:] == [
        "001|0-5|word|Hello",
        "002|6-11|word|world",
        "003|11-12|punct|.",
    ]


def test_text_is_cleaned_before_tokenizing():
    sheet = render_sheet("I don’t  know—really!!!!!", "c7")
    assert sheet == "\n".join([
        "# sheet c7 (7 tokens)",
        "001|0-1|word|I",
        "002|2-4|word|do",
        "003|4-7|clitic|n't",
        "004|8-12|word|know",
        "005|13-15|punct|--",
        "006|16-22|word|really",
        "007|22-25|punct|!!!",
    ])


def test_urls_stay_whole_and_can_be_masked():
    text = "See https://ex.am/ple?q=1. Now"
    plain = render_sheet(text, "u").splitlines()
    masked = render_sheet(text, "u", mask_urls=True).splitlines()
    assert plain[0] == "# sheet u (4 tokens)"
    assert plain[2] == "002|4-25|url|https://ex.am/ple?q=1"
    assert plain[3] == "003|25-26|punct|."
    assert masked[2] == "002|4-25|url|<link>"
    assert masked[3:] == plain[3:]


def test_numbers_and_abbreviations_are_single_tokens():
    sheet = render_sheet("Dr. Lee paid 3,500.75 e.g. today", "n")
    assert sheet.splitlines()[1:] == [
        "001|0-3|abbr|Dr.",
        "002|4-7|word|Lee",
        "003|8-12|word|paid",
        "004|13-21|num|3,500.75",
        "005|22-26|abbr|e.g.",
        "006|27-32|word|today",
    ]


def test_document_with_nothing_left_after_cleaning_has_only_a_header():
    assert render_sheet(" ​­ \n", "blank") == "# sheet blank (0 tokens)"
