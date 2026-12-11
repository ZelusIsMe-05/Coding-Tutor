from entitled.patterns import PatternChunker


def test_tokens_outside_matches_are_tagged_o():
    chunker = PatternChunker().add_names("LOC", ["Lisbon", "Porto"])
    assert chunker.chunk_tags("Trains from Lisbon to Porto, daily.") == [
        ("Trains", "O"), ("from", "O"), ("Lisbon", "B-LOC"), ("to", "O"),
        ("Porto", "B-LOC"), (",", "O"), ("daily", "O"), (".", "O"),
    ]


def test_longer_match_beats_an_earlier_overlapping_one():
    chunker = (
        PatternChunker()
        .add_names("PER", ["Louis Armstrong"])
        .add_rule("FAC", r"\b[A-Z][a-z]+ International Airport\b")
    )
    assert chunker.chunk_tags("Flights to Louis Armstrong International Airport resumed") == [
        ("Flights", "O"), ("to", "O"), ("Louis", "O"), ("Armstrong", "B-FAC"),
        ("International", "I-FAC"), ("Airport", "I-FAC"), ("resumed", "O"),
    ]


def test_equally_long_overlap_keeps_the_earlier_start():
    chunker = (
        PatternChunker()
        .add_names("LOC", ["Jordan River", "Jordan"])
        .add_rule("PER", r"\b(?:Ann|Omar) [A-Z][a-z]+\b")
    )
    assert chunker.chunk_tags("Ann Jordan River cruises") == [
        ("Ann", "B-PER"), ("Jordan", "I-PER"), ("River", "O"), ("cruises", "O"),
    ]


def test_identical_spans_go_to_the_rule_added_first():
    chunker = PatternChunker().add_names("LOC", ["Georgia"]).add_names("PER", ["Georgia", "Georgia May"])
    assert chunker.chunk_tags("Georgia May voted in Georgia") == [
        ("Georgia", "B-PER"), ("May", "I-PER"), ("voted", "O"), ("in", "O"), ("Georgia", "B-LOC"),
    ]


def test_bilou_scheme_marks_last_and_unit_tokens():
    chunker = PatternChunker(scheme="BILOU").add_rule("PER", r"\b(?:Dr|Mr|Ms)\. [A-Z][a-z]+").add_names("LOC", ["Oslo"])
    assert chunker.chunk_tags("Dr. Berg flew to Oslo") == [
        ("Dr", "B-PER"), (".", "I-PER"), ("Berg", "L-PER"), ("flew", "O"), ("to", "O"), ("Oslo", "U-LOC"),
    ]


def test_matches_that_cut_through_a_token_are_ignored():
    chunker = PatternChunker().add_rule("NUM", r"\d+")
    assert chunker.chunk_tags("Route 66A or 7") == [("Route", "O"), ("66A", "O"), ("or", "O"), ("7", "B-NUM")]


def test_empty_text_and_texts_without_matches():
    chunker = PatternChunker().add_names("LOC", ["Oslo"])
    assert chunker.chunk_tags("") == []
    assert chunker.chunk_tags("Nothing to see here") == [("Nothing", "O"), ("to", "O"), ("see", "O"), ("here", "O")]
