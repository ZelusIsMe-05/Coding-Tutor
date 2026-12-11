import pytest

from matchstick.mapper import SchemaMapper


def test_header_that_cleans_to_a_field_scores_one():
    mapper = SchemaMapper(["date_of_birth", "email"])
    assert mapper.assign(["Date of Birth ", "EMAIL"]) == [
        ("Date of Birth ", "date_of_birth", 1.0),
        ("EMAIL", "email", 1.0),
    ]


def test_abbreviations_are_scored_with_the_project_metric():
    mapper = SchemaMapper(["quantity", "unit_price", "date_of_birth"])
    assert mapper.assign(["QNTY", "Unit Pr.", "DOB"]) == [
        ("QNTY", "quantity", 0.85),
        ("Unit Pr.", "unit_price", 0.91),
        ("DOB", "date_of_birth", 0.769),
    ]


def test_threshold_is_the_mappers_minimum_score():
    mapper = SchemaMapper(["quantity", "date_of_birth"], min_score=0.8)
    assert mapper.assign(["QNTY", "DOB"]) == [("QNTY", "quantity", 0.85)]


def test_best_pairs_claim_fields_first():
    single = SchemaMapper(["unit_price"])
    assert single.assign(["Unit", "Unit Price"]) == [("Unit Price", "unit_price", 1.0)]
    double = SchemaMapper(["unit_price", "units"])
    assert double.assign(["Unit", "Unit Price"]) == [
        ("Unit", "units", 0.94),
        ("Unit Price", "unit_price", 1.0),
    ]


def test_equal_scores_prefer_earlier_header_then_earlier_field():
    mapper = SchemaMapper(["start_date", "sales_date"])
    assert mapper.assign(["SD", "sd"]) == [
        ("SD", "start_date", 0.76),
        ("sd", "sales_date", 0.76),
    ]


def test_headers_without_a_good_field_are_left_out():
    mapper = SchemaMapper(["date_of_birth", "unit_price"])
    assert mapper.assign(["Notes", "D"]) == []
    assert mapper.assign([]) == []


def test_duplicate_headers_are_rejected():
    mapper = SchemaMapper(["quantity"])
    with pytest.raises(ValueError):
        mapper.assign(["qty", "qty"])
