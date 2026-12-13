import pytest

from winnow.models import LabelModel, LinearModel

WEIGHTS = {
    "spam": {"free": 2.0, "offer": 1.0, "<num>": 0.75},
    "ham": {"meeting": 2.0, "notes": 1.0, "agenda": 1.5},
}


def make_model():
    return LinearModel(WEIGHTS, bias={"ham": 0.5})


class SizeModel(LabelModel):
    """Calls a text long when it has more than three and a half features."""

    def __init__(self):
        super().__init__(["short", "long"])

    def label_scores(self, bag):
        return {"short": 3.5, "long": float(sum(bag.values()))}


def test_highest_scoring_label_wins():
    model = make_model()
    assert model.predict("Meeting notes attached") == "ham"


def test_punctuation_and_stopwords_do_not_hide_features():
    model = make_model()
    # offer -> spam 1.0; meeting -> ham 2.0 + bias 0.5
    assert model.predict("Offer feedback on the meeting.") == "ham"


def test_numbers_are_folded_into_one_feature():
    model = make_model()
    # two numbers -> 2 * 0.75 = 1.5 for spam, ham keeps only its 0.5 bias
    assert model.predict("Win 1000 now, 24 hours only") == "spam"


def test_text_without_features_is_rejected():
    model = make_model()
    with pytest.raises(ValueError):
        model.predict("Of the, AND to")
    with pytest.raises(ValueError):
        model.predict("!!!")


def test_tally_counts_every_prediction():
    model = make_model()
    assert model.predict("free offer") == "spam"
    assert model.predict("meeting agenda") == "ham"
    assert model.predict("FREE 2 free") == "spam"
    assert model.tally() == {"spam": 2, "ham": 1}


def test_rejected_text_is_not_counted():
    model = make_model()
    model.predict("free offer")
    with pytest.raises(ValueError):
        model.predict("the of")
    assert model.tally() == {"spam": 1, "ham": 0}


def test_ties_go_to_first_declared_label():
    first = LinearModel({"sports": {"match": 1.0}, "politics": {"vote": 1.0}})
    second = LinearModel({"politics": {"vote": 1.0}, "sports": {"match": 1.0}})
    assert first.predict("match vote") == "sports"
    assert second.predict("match vote") == "politics"


def test_any_concrete_model_scores_through_its_own_hook():
    model = SizeModel()
    assert model.predict("one two three four") == "long"
    assert model.predict("the one and the two") == "short"
    assert model.tally() == {"short": 1, "long": 1}
