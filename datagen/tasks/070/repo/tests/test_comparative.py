import pytest

from comparo.degrees import DegreeInflector


def test_two_syllable_adjectives_still_take_er():
    inflector = DegreeInflector()
    assert inflector.comparative("clever") == "cleverer"
    assert inflector.comparative("narrow") == "narrower"


def test_longer_adjectives_take_more():
    inflector = DegreeInflector()
    assert inflector.comparative("beautiful") == "more beautiful"
    assert inflector.comparative("expensive") == "more expensive"


def test_syllables_are_counted_with_the_project_rules():
    inflector = DegreeInflector()
    assert inflector.comparative("polite") == "politer"
    assert inflector.comparative("terrible") == "more terrible"
    assert inflector.comparative("slippery") == "more slippery"


def test_spelling_changes_when_adding_er():
    inflector = DegreeInflector()
    forms = [inflector.comparative(w) for w in ["big", "happy", "large", "grey", "new", "cool"]]
    assert forms == ["bigger", "happier", "larger", "greyer", "newer", "cooler"]


def test_listed_adjectives_take_more_and_the_list_can_be_replaced():
    inflector = DegreeInflector()
    assert inflector.comparative("fun") == "more fun"
    assert inflector.comparative("Real") == "more real"
    inflector.periphrastic = [" Fond", "glad"]
    assert inflector.comparative("fond") == "more fond"
    assert inflector.comparative("fun") == "funner"


def test_input_is_normalized_and_empty_input_rejected():
    inflector = DegreeInflector()
    assert inflector.comparative("  Big ") == "bigger"
    with pytest.raises(ValueError):
        inflector.comparative("   ")
