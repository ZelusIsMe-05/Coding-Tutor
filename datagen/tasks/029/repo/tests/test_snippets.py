import pytest

from glimpse.snippets import UnknownStyle, build_snippet

TEXT = (
    "Search engines rank pages by relevance. Ranking uses many signals; "
    "snippets show the matching words!\nUsers scan snippets quickly. Nothing else matters here."
)


def test_best_passages_are_marked_and_kept_in_document_order():
    assert build_snippet(TEXT, "rank snippet scan") == (
        "Search engines [rank] pages by relevance. ... Users [scan] [snippets] quickly."
    )


def test_query_terms_match_inflected_forms():
    assert build_snippet(TEXT, "Snippet matches") == (
        "[snippets] show the [matching] words! ... Users scan [snippets] quickly."
    )


def test_max_passages_keeps_only_the_best_passage():
    assert build_snippet(TEXT, "rank snippet scan", max_passages=1) == "Users [scan] [snippets] quickly."


def test_semicolons_and_line_breaks_end_passages():
    assert build_snippet(TEXT, "signals") == "Ranking uses many [signals];"
    notes = "Release notes\nThe parser now handles tables. Tables render faster"
    assert build_snippet(notes, "release tables") == (
        "[Release] notes ... The parser now handles [tables]."
    )


def test_style_is_resolved_by_name_or_alias():
    assert build_snippet(TEXT, "rank", style=" Web ") == (
        "Search engines <mark>rank</mark> pages by relevance. &hellip; <mark>Ranking</mark> uses many signals;"
    )
    assert build_snippet(TEXT, "quickly", style="TERMINAL") == "Users scan snippets \x1b[1mquickly\x1b[22m."


def test_unknown_style_is_rejected():
    with pytest.raises(UnknownStyle):
        build_snippet(TEXT, "rank", style="markdown")


def test_no_matching_passage_gives_empty_string():
    assert build_snippet(TEXT, "zebra crossing") == ""
    assert build_snippet(TEXT, "") == ""


def test_max_passages_below_one_is_rejected():
    with pytest.raises(ValueError):
        build_snippet(TEXT, "rank", max_passages=0)
